//! Playback clock: position in the clip, accounting for speed and looping.
//!
//! Time comes from the caller's monotonic clock (compositor frames), so all
//! functions are pure and testable without sleep.

use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct PlaybackClock {
    started: Option<Instant>,
    speed: f64,
    looped: bool,
}

impl PlaybackClock {
    pub fn new(speed: f64, looped: bool) -> Self {
        Self {
            started: None,
            speed: crate::config::sanitize_speed(speed),
            looped,
        }
    }

    /// Position at `now`. The first call starts the clock.
    ///
    /// `duration == None` means unknown length (live stream): just elapsed time
    /// scaled by speed. Without looping, the position clamps to the clip's last moment.
    pub fn position(&mut self, now: Instant, duration: Option<Duration>) -> Duration {
        let started = *self.started.get_or_insert(now);
        let raw = now.saturating_duration_since(started).mul_f64(self.speed);
        match duration {
            Some(d) if !d.is_zero() => {
                if self.looped {
                    Duration::from_nanos((raw.as_nanos() % d.as_nanos()) as u64)
                } else {
                    raw.min(d.saturating_sub(Duration::from_nanos(1)))
                }
            }
            _ => raw,
        }
    }

    pub fn restart(&mut self) {
        self.started = None;
    }

    pub fn speed(&self) -> f64 {
        self.speed
    }

    pub fn looped(&self) -> bool {
        self.looped
    }
}

/// Phase-locked real-time frame-rate limiter operating in wall-scaled playback time.
///
/// Skipping intermediate frames preserves 1:1 playback speed (never slows down media)
/// while letting videos and GIFs drop work *before* expensive copy/compute/YUV/upload.
/// A small timestamp tolerance (`min(min_gap / 6, 4 ms)`) plus early-accept re-anchoring
/// absorbs container quantization (e.g. 1 ms Matroska/MP4 ticks `0, 16, 32, 48, 64, 81 ms`,
/// `60.03 fps`, or `59.94 fps -> 30 fps`) without drift or double-skips.
#[derive(Debug, Clone, Copy)]
pub struct FpsGate {
    min_gap: Option<Duration>,
    tol: Duration,
    next: Option<Duration>,
}

impl FpsGate {
    pub fn new(max_fps: u16) -> Self {
        let clamped = crate::config::sanitize_max_fps(i64::from(max_fps));
        let min_gap = (clamped > 0).then(|| {
            let f = u64::from(clamped);
            Duration::from_nanos((1_000_000_000 + f / 2) / f)
        });
        let tol = min_gap.map_or(Duration::ZERO, |g| (g / 6).min(Duration::from_millis(4)));
        Self {
            min_gap,
            tol,
            next: None,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.min_gap.is_some()
    }

    pub fn min_gap(&self) -> Option<Duration> {
        self.min_gap
    }

    pub fn reset(&mut self) {
        self.next = None;
    }

    /// Wall-scaled playback time when the next frame will be accepted, if anchored.
    pub fn next_due(&self) -> Option<Duration> {
        self.next
    }

    /// Returns `true` if a frame at wall-scaled timestamp `wall_pts` should be kept.
    /// Re-anchors to `wall_pts + min_gap` when accepted slightly early (`wall_pts < target`,
    /// preventing cumulative drift on slightly-over-60 / 1 ms quantized streams) or when the
    /// native stream is slower / jumps ahead; grid-locks `target + min_gap` otherwise.
    pub fn accept(&mut self, wall_pts: Duration) -> bool {
        let Some(gap) = self.min_gap else {
            return true;
        };
        let Some(target) = self.next else {
            self.next = Some(wall_pts.saturating_add(gap));
            return true;
        };
        // Backwards jump (e.g. loop wrap without explicit reset): re-anchor cleanly.
        if wall_pts.saturating_add(gap) < target {
            self.next = Some(wall_pts.saturating_add(gap));
            return true;
        }
        if wall_pts.saturating_add(self.tol) < target {
            return false;
        }
        if wall_pts < target || wall_pts >= target.saturating_add(gap) {
            self.next = Some(wall_pts.saturating_add(gap));
        } else {
            self.next = Some(target.saturating_add(gap));
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(v: u64) -> Duration {
        Duration::from_millis(v)
    }

    #[test]
    fn loops_over_duration() {
        let t0 = Instant::now();
        let mut c = PlaybackClock::new(1.0, true);
        assert_eq!(c.position(t0, Some(ms(1000))), ms(0));
        assert_eq!(c.position(t0 + ms(1500), Some(ms(1000))), ms(500));
    }

    #[test]
    fn speed_scales_time() {
        let t0 = Instant::now();
        let mut c = PlaybackClock::new(2.0, true);
        c.position(t0, None);
        assert_eq!(c.position(t0 + ms(300), None), ms(600));
    }

    #[test]
    fn no_loop_clamps_to_last_moment() {
        let t0 = Instant::now();
        let mut c = PlaybackClock::new(1.0, false);
        c.position(t0, Some(ms(1000)));
        assert_eq!(
            c.position(t0 + ms(5000), Some(ms(1000))),
            ms(1000) - Duration::from_nanos(1)
        );
    }

    #[test]
    fn restart_resets_origin() {
        let t0 = Instant::now();
        let mut c = PlaybackClock::new(1.0, true);
        c.position(t0, None);
        c.restart();
        assert_eq!(c.position(t0 + ms(700), None), ms(0));
    }

    #[test]
    fn fps_gate_disabled_accepts_all() {
        let mut g = FpsGate::new(0);
        assert!(!g.is_enabled());
        assert_eq!(g.min_gap(), None);
        assert_eq!(g.next_due(), None);
        for i in 0..10 {
            assert!(g.accept(Duration::from_millis(i)));
            assert_eq!(g.next_due(), None);
        }
    }

    #[test]
    fn fps_gate_60_to_30_keeps_exact_even_frames() {
        let mut g = FpsGate::new(30);
        assert!(g.is_enabled());
        assert!(g.min_gap().is_some());
        let mut kept = Vec::new();
        for i in 0..120u64 {
            let pts = Duration::from_nanos(i * 1_000_000_000 / 60);
            if g.accept(pts) {
                kept.push(i);
            }
        }
        assert_eq!(kept.len(), 60);
        assert!(kept.iter().enumerate().all(|(k, &f)| f == (k as u64) * 2));
    }

    #[test]
    fn fps_gate_59_94_and_mkv_quantized_to_30_never_double_skips() {
        // 59.94 fps = 1001 / 60000 s per frame
        let mut g = FpsGate::new(30);
        let mut last_kept: Option<u64> = None;
        let mut kept = 0u64;
        for i in 0..180u64 {
            let pts = Duration::from_nanos(i * 1_001_000_000 / 60);
            if g.accept(pts) {
                if let Some(prev) = last_kept {
                    assert_eq!(i - prev, 2, "frame {i} after {prev} should not double-skip");
                }
                last_kept = Some(i);
                kept += 1;
            }
        }
        assert_eq!(kept, 90);

        // MKV 1ms quantized 60fps timestamps (0, 17, 33, 50, 67, 83, 100, ...)
        let mut g_mkv = FpsGate::new(30);
        let mkv_ms: Vec<u64> = (0..60u64).map(|i| (i * 1000 + 30) / 60).collect();
        let kept_idx: Vec<usize> = mkv_ms
            .iter()
            .enumerate()
            .filter_map(|(idx, &t)| g_mkv.accept(ms(t)).then_some(idx))
            .collect();
        assert_eq!(kept_idx.len(), 30);
        assert!(kept_idx.iter().enumerate().all(|(k, &idx)| idx == k * 2));
    }

    #[test]
    fn fps_gate_60_03_integer_ms_quantized_stays_at_30fps_without_drift() {
        // Slightly-over-60 fps (60.03 fps) with 1 ms floored MP4 timestamps (like 1.mp4)
        // plus steeper 16 ms-step quantized PTS (0, 16, 32, 48, 64, 81, 97, 113, 130, ...):
        // must keep every 2nd frame (~300/600) with zero 50 ms gaps.
        for fps_hundredths in [6003u64, 6150u64] {
            let mut g = FpsGate::new(30);
            let mut kept_pts = Vec::new();
            let mut last_idx: Option<usize> = None;
            for i in 0..600usize {
                let t_ms = (i as u64) * 100_000 / fps_hundredths;
                if g.accept(ms(t_ms)) {
                    if let Some(prev) = last_idx {
                        assert_eq!(
                            i - prev,
                            2,
                            "fps={fps_hundredths}/100: frame {i} after {prev} had unexpected gap"
                        );
                    }
                    if let Some(&prev_t) = kept_pts.last() {
                        assert!(
                            t_ms - prev_t <= 36,
                            "fps={fps_hundredths}/100: gap {} ms > 36 ms at frame {i}",
                            t_ms - prev_t
                        );
                    }
                    last_idx = Some(i);
                    kept_pts.push(t_ms);
                }
            }
            assert_eq!(kept_pts.len(), 300, "fps={fps_hundredths}/100");
        }
    }

    #[test]
    fn fps_gate_slower_stream_passes_untouched_and_60_to_24_averages_24() {
        // 24fps under 30fps cap: every frame accepted
        let mut g24 = FpsGate::new(30);
        let mut kept = 0;
        for i in 0..48u64 {
            let pts = Duration::from_nanos(i * 1_000_000_000 / 24);
            if g24.accept(pts) {
                kept += 1;
            }
        }
        assert_eq!(kept, 48);

        // 60fps under 24fps cap over 10s -> 240 frames
        let mut g_down = FpsGate::new(24);
        let mut kept_down = 0;
        for i in 0..600u64 {
            let pts = Duration::from_nanos(i * 1_000_000_000 / 60);
            if g_down.accept(pts) {
                kept_down += 1;
            }
        }
        assert_eq!(kept_down, 240);
    }

    #[test]
    fn fps_gate_reset_and_backwards_loop_reanchor() {
        let mut g = FpsGate::new(30);
        assert!(g.accept(ms(1000)));
        assert!(!g.accept(ms(1016)));
        // Backwards jump (loop wrap) re-anchors and accepts frame 0
        assert!(g.accept(ms(0)));
        assert!(g.next_due().is_some());
        g.reset();
        assert_eq!(g.next_due(), None);
        assert!(g.accept(ms(5)));
    }
}
