//! Extra rects from other plugins (e.g. gloview: previews of no_screen_share
//! windows as overlay tiles).
//!
//! API v2 (`include/noshare_cover_api.h`):
//! - each plugin gets its own client: `register` → id, so no other client can
//!   wipe its rects;
//! - `set_rects(client, monitor, rects[])` atomically replaces the client's set on
//!   a monitor: no "cleared but not re-added yet" window, so no flicker;
//! - fill: black or the cover of a specific window (by Hyprland window address,
//!   as in `hyprctl clients`), so the overlay tile shows the same image
//!   as the window itself in the screencast;
//! - `set_overlay` is `set_rects` for a client whose picture lies over every window of
//!   the monitor (an open overview): the windows below get no covers of their own then.
//!   It holds for the picture it was said for: the next one starts without it
//!   (`end_overlays`), so a client that forgets it leaves nothing uncovered;
//! - `set_tiles` is `set_overlay` for a client that also tells which windows lie over the
//!   hidden ones on its picture, so that the covers go under them;
//! - `unregister` removes everything the client holds (call it on plugin unload).
//!
//! API v1 (`nsc_api_clear_extra_rects` / `nsc_api_add_extra_rect`)
//! works as before: it's the "legacy" client with black fill.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};

pub const API_VERSION: u32 = 2;

/// How to fill a rect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum Fill {
    Black = 0,
    /// Cover of `window`; black if the window doesn't exist or has no cover.
    WindowCover = 1,
    /// Not a cover: `window` itself is shown here, over the covers before it (tiles only).
    Window = 2,
}

impl Fill {
    fn from_raw(v: u32) -> Self {
        if v == Fill::WindowCover as u32 {
            Fill::WindowCover
        } else {
            Fill::Black
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CoverRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub rounding: f64,
    /// Hyprland window address (as `address` in `hyprctl clients`), 0 = no window.
    pub window: u64,
    pub fill: Fill,
    /// Tiles of one group lie on one another in their order, those of group 0 on all.
    pub group: u32,
    /// `NOSHARE_COVER_TILE_*`
    pub flags: u32,
    /// How bright the client shows it, 1 = as it is.
    pub brightness: f64,
}

impl CoverRect {
    fn sane(&self) -> Option<Self> {
        let finite = [self.x, self.y, self.w, self.h]
            .iter()
            .all(|v| v.is_finite());
        (finite && self.w > 0.0 && self.h > 0.0).then(|| Self {
            rounding: if self.rounding.is_finite() {
                self.rounding.max(0.0)
            } else {
                0.0
            },
            brightness: if self.brightness.is_finite() {
                self.brightness.clamp(0.0, 1.0)
            } else {
                1.0
            },
            ..*self
        })
    }
}

/// A rect as the renderer sees it (with its monitor).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MonitorRect {
    pub monitor: i64,
    pub rect: CoverRect,
}

#[derive(Debug)]
struct Client {
    id: u64,
    name: String,
    rects: Vec<MonitorRect>,
    /// Monitors where its picture lies over every window (see `set_overlay`).
    overlays: Vec<i64>,
}

#[derive(Debug)]
struct Clients {
    list: Vec<Client>,
    next_id: u64,
}

/// Client id for the old v1 API.
pub const LEGACY_CLIENT: u64 = 1;
/// Max rects per client: protects against a leak in another plugin.
const MAX_RECTS_PER_CLIENT: usize = 4096;

static CLIENTS: Mutex<Clients> = Mutex::new(Clients {
    list: Vec::new(),
    next_id: LEGACY_CLIENT + 1,
});
static HAS_RECTS: AtomicBool = AtomicBool::new(false);

fn refresh_has_rects(c: &Clients) {
    HAS_RECTS.store(
        c.list.iter().any(|cl| !cl.rects.is_empty()),
        Ordering::Release,
    );
}

/// Fast lock-free check: whether any client currently holds at least one extra rect.
pub fn has_any() -> bool {
    HAS_RECTS.load(Ordering::Acquire)
}

fn clients() -> MutexGuard<'static, Clients> {
    // a poisoned mutex is harmless here: it only holds data, take it as is
    CLIENTS.lock().unwrap_or_else(|e| e.into_inner())
}

fn client_mut(c: &mut Clients, id: u64) -> Option<&mut Client> {
    c.list.iter_mut().find(|cl| cl.id == id)
}

fn legacy(c: &mut Clients) -> &mut Client {
    if let Some(pos) = c.list.iter().position(|cl| cl.id == LEGACY_CLIENT) {
        return &mut c.list[pos];
    }
    c.list.push(Client {
        id: LEGACY_CLIENT,
        name: "legacy".into(),
        rects: Vec::new(),
        overlays: Vec::new(),
    });
    let last = c.list.len() - 1;
    &mut c.list[last]
}

/// New client. The name is for debugging (who left the rects behind).
pub fn register(name: &str) -> u64 {
    let mut c = clients();
    let id = c.next_id;
    c.next_id += 1;
    c.list.push(Client {
        id,
        name: name.chars().take(64).collect(),
        rects: Vec::new(),
        overlays: Vec::new(),
    });
    id
}

pub fn unregister(id: u64) {
    let mut c = clients();
    c.list.retain(|cl| cl.id != id);
    refresh_has_rects(&c);
    gone_list().retain(|g| g.client != id);
}

fn set_rects_iter(
    id: u64,
    monitor: i64,
    rects: impl IntoIterator<Item = CoverRect>,
    overlay: bool,
) -> bool {
    let mut c = clients();
    let Some(cl) = client_mut(&mut c, id) else {
        return false;
    };
    cl.overlays.retain(|&m| m != monitor);
    if overlay {
        cl.overlays.push(monitor);
    }
    cl.rects.retain(|r| r.monitor != monitor);
    let room = MAX_RECTS_PER_CLIENT.saturating_sub(cl.rects.len());
    cl.rects.extend(
        rects
            .into_iter()
            .filter_map(|r| r.sane())
            .take(room)
            .map(|rect| MonitorRect { monitor, rect }),
    );
    refresh_has_rects(&c);
    true
}

/// Replace all of the client's rects on a monitor. An empty list clears the monitor.
/// `false` if the client doesn't exist (never registered or already unregistered).
pub fn set_rects(id: u64, monitor: i64, rects: &[CoverRect]) -> bool {
    set_rects_iter(id, monitor, rects.iter().copied(), false)
}

/// `set_rects` of a client whose picture covers the whole monitor and lies over every
/// window there, in the frame under way: nobody sees the windows, so only the rects are
/// covered, and whatever the client left without one is its own to answer for.
pub fn set_overlay(id: u64, monitor: i64, rects: &[CoverRect]) -> bool {
    set_rects_iter(id, monitor, rects.iter().copied(), true)
}

/// Whether some client's picture lies over the windows of a monitor.
pub fn overlaid(monitor: i64) -> bool {
    clients()
        .list
        .iter()
        .any(|cl| cl.overlays.contains(&monitor))
}

/// A new picture of the monitor is drawn: whoever lies over its windows has to say so again.
pub fn end_overlays(monitor: i64) {
    for cl in &mut clients().list {
        cl.overlays.retain(|&m| m != monitor);
    }
}

/// The monitor is gone, and the next one may get its number.
pub fn forget_monitor(monitor: i64) {
    let mut c = clients();
    for cl in &mut c.list {
        cl.overlays.retain(|&m| m != monitor);
        cl.rects.retain(|r| r.monitor != monitor);
    }
    refresh_has_rects(&c);
}

/// What one client says about a monitor: its id, its rects there, whether it is an overlay.
type Said = (u64, Vec<CoverRect>, bool);

/// What was said for the picture on the monitor, while a capture draws one of its own
/// (without the surfaces with a transparent cover), for which clients speak anew.
static PUT_BY: Mutex<Vec<(i64, Vec<Said>)>> = Mutex::new(Vec::new());

fn put_by() -> MutexGuard<'static, Vec<(i64, Vec<Said>)>> {
    PUT_BY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Puts the clients' words about a monitor by. The rects stay for whoever says nothing.
pub fn redraw_begins(monitor: i64) {
    let said = clients()
        .list
        .iter()
        .map(|cl| {
            let rects = cl.rects.iter().filter(|r| r.monitor == monitor);
            (
                cl.id,
                rects.map(|r| r.rect).collect(),
                cl.overlays.contains(&monitor),
            )
        })
        .collect();
    put_by().push((monitor, said));
    end_overlays(monitor);
}

/// And takes them back: they belong to the picture that is still on the monitor.
pub fn redraw_ends() {
    let Some((monitor, said)) = put_by().pop() else {
        return;
    };
    for (id, rects, overlay) in said {
        set_rects_iter(id, monitor, rects, overlay);
    }
}

/// Clear the client's rects on all monitors, keeping it registered.
fn clear_client(id: u64) -> bool {
    let mut c = clients();
    match client_mut(&mut c, id) {
        Some(cl) => {
            cl.rects.clear();
            cl.overlays.clear();
            refresh_has_rects(&c);
            true
        }
        None => false,
    }
}

/// All rects on a monitor from all clients (a copy, so the lock isn't held while drawing).
#[cfg(test)]
pub fn for_monitor(monitor: i64) -> Vec<CoverRect> {
    if !has_any() {
        return Vec::new();
    }
    clients()
        .list
        .iter()
        .flat_map(|cl| cl.rects.iter())
        .filter(|r| r.monitor == monitor)
        .map(|r| r.rect)
        .collect()
}

/// Visits every rect on `monitor` under the lock without allocating a temporary `Vec`,
/// passing its index and value to `visit`. Returns the total count on that monitor.
pub fn visit_monitor(monitor: i64, mut visit: impl FnMut(usize, CoverRect)) -> usize {
    if !has_any() {
        return 0;
    }
    let c = clients();
    let mut total = 0;
    for cl in &c.list {
        for r in &cl.rects {
            if r.monitor == monitor {
                visit(total, r.rect);
                total += 1;
            }
        }
    }
    total
}

/// Tests that touch the global client list (directly, or through `nsc_shutdown`,
/// which calls `reset`) take this lock: they run in parallel, and a reset in one of
/// them would pull clients out from under another.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
pub(crate) fn test_lock() -> MutexGuard<'static, ()> {
    TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reset on plugin unload.
pub fn reset() {
    let mut c = clients();
    c.list.clear();
    c.next_id = LEGACY_CLIENT + 1;
    refresh_has_rects(&c);
    gone_list().clear();
    put_by().clear();
}

/// For debugging: how many rects each client holds.
pub fn debug_summary() -> Vec<(String, usize)> {
    clients()
        .list
        .iter()
        .map(|cl| (cl.name.clone(), cl.rects.len()))
        .collect()
}

// ---------------------------------------------------------------- API v1

pub fn legacy_clear() {
    let mut c = clients();
    legacy(&mut c).rects.clear();
    refresh_has_rects(&c);
}

pub fn legacy_add(monitor: i64, x: f64, y: f64, w: f64, h: f64, rounding: f64) {
    let rect = CoverRect {
        x,
        y,
        w,
        h,
        rounding,
        window: 0,
        fill: Fill::Black,
        group: 0,
        flags: 0,
        brightness: 1.0,
    };
    let Some(rect) = rect.sane() else { return };
    let mut c = clients();
    let cl = legacy(&mut c);
    if cl.rects.len() < MAX_RECTS_PER_CLIENT {
        cl.rects.push(MonitorRect { monitor, rect });
        refresh_has_rects(&c);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_api_clear_extra_rects() {
    let _ = std::panic::catch_unwind(legacy_clear);
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_api_add_extra_rect(
    monitor_id: i32,
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    rounding: f64,
) {
    let _ = std::panic::catch_unwind(|| legacy_add(i64::from(monitor_id), x, y, w, h, rounding));
}

// ---------------------------------------------------------------- API v2 (C)

/// `noshare_cover_rect` from the public header.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CRect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub rounding: f64,
    pub window: u64,
    pub fill: u32,
}

impl From<&CRect> for CoverRect {
    fn from(r: &CRect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            w: r.w,
            h: r.h,
            rounding: r.rounding,
            window: r.window,
            fill: Fill::from_raw(r.fill),
            group: 0,
            flags: 0,
            brightness: 1.0,
        }
    }
}

/// `noshare_cover_tile` from the public header.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CTile {
    pub rect: CRect,
    pub group: u32,
    pub flags: u32,
    pub brightness: f64,
}

impl From<&CTile> for CoverRect {
    fn from(t: &CTile) -> Self {
        let rect = Self::from(&t.rect);
        Self {
            // only here: in a plain set it is an unknown fill, and those are black
            fill: if t.rect.fill == Fill::Window as u32 {
                Fill::Window
            } else {
                rect.fill
            },
            group: t.group,
            flags: t.flags,
            brightness: t.brightness,
            ..rect
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_api_api_version() -> u32 {
    API_VERSION
}

/// # Safety
/// `name` is a NUL-terminated string or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_api_register_client(name: *const std::ffi::c_char) -> u64 {
    std::panic::catch_unwind(|| {
        let name = if name.is_null() {
            String::from("?")
        } else {
            unsafe { std::ffi::CStr::from_ptr(name) }
                .to_string_lossy()
                .into_owned()
        };
        register(&name)
    })
    .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_api_unregister_client(client: u64) {
    let _ = std::panic::catch_unwind(|| unregister(client));
}

/// # Safety
/// `rects` points to `count` elements (or NULL when `count == 0`).
unsafe fn set_from_c<T>(
    client: u64,
    monitor_id: i32,
    rects: *const T,
    count: usize,
    overlay: bool,
) -> bool
where
    for<'a> CoverRect: From<&'a T>,
{
    crate::ffi::guard(false, || {
        let monitor = i64::from(monitor_id);
        if count == 0 {
            return set_rects_iter(client, monitor, [], overlay);
        }
        if rects.is_null() {
            return false;
        }
        // Reject physically impossible counts (e.g. negative int cast to size_t / usize::MAX)
        // before touching `rects`, avoiding both `from_raw_parts` UB and stack overreads.
        let Some(total_bytes) = count.checked_mul(std::mem::size_of::<T>()) else {
            return false;
        };
        if total_bytes > isize::MAX as usize {
            return false;
        }
        let n = count.min(MAX_RECTS_PER_CLIENT);
        let slice = unsafe { std::slice::from_raw_parts(rects, n) };
        set_rects_iter(client, monitor, slice.iter().map(CoverRect::from), overlay)
    })
}

/// # Safety
/// `rects` points to `count` elements (or NULL when `count == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_api_set_rects(
    client: u64,
    monitor_id: i32,
    rects: *const CRect,
    count: usize,
) -> bool {
    unsafe { set_from_c(client, monitor_id, rects, count, false) }
}

/// # Safety
/// `rects` points to `count` elements (or NULL when `count == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_api_set_overlay(
    client: u64,
    monitor_id: i32,
    rects: *const CRect,
    count: usize,
) -> bool {
    unsafe { set_from_c(client, monitor_id, rects, count, true) }
}

/// # Safety
/// `tiles` points to `count` elements (or NULL when `count == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_api_set_tiles(
    client: u64,
    monitor_id: i32,
    tiles: *const CTile,
    count: usize,
) -> bool {
    unsafe { set_from_c(client, monitor_id, tiles, count, true) }
}

#[unsafe(no_mangle)]
pub extern "C" fn nsc_api_clear_client_rects(client: u64) -> bool {
    std::panic::catch_unwind(|| clear_client(client)).unwrap_or(false)
}

// ---------------------------------------------------------------- "going away"

/// Client callback: noshare-cover is unloading. Called from PLUGIN_EXIT after the
/// renderMonitor hook is removed and before the core stops: the client must drop
/// all pointers to our functions and may take over renderMonitor right away.
pub type GoneCb = unsafe extern "C" fn(user: *mut std::ffi::c_void);

struct Gone {
    client: u64,
    cb: GoneCb,
    user: usize,
}

static GONE: Mutex<Vec<Gone>> = Mutex::new(Vec::new());

fn gone_list() -> std::sync::MutexGuard<'static, Vec<Gone>> {
    GONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// # Safety
/// `cb` is a valid function; `user` lives until it's called or unset (cb = NULL).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nsc_api_set_gone_callback(
    client: u64,
    cb: Option<GoneCb>,
    user: *mut std::ffi::c_void,
) -> bool {
    crate::ffi::guard(false, || {
        let mut c = clients();
        if client_mut(&mut c, client).is_none() {
            return false;
        }
        let mut g = gone_list();
        g.retain(|x| x.client != client);
        if let Some(cb) = cb {
            g.push(Gone {
                client,
                cb,
                user: user as usize,
            });
        }
        true
    })
}

/// Send "going away" to all clients. The list is taken out before calling:
/// a callback may call our own functions (unregister) without deadlocking.
#[unsafe(no_mangle)]
pub extern "C" fn nsc_api_notify_gone() {
    crate::ffi::guard((), || {
        let list = std::mem::take(&mut *gone_list());
        for g in list {
            crate::ffi::guard((), || unsafe { (g.cb)(g.user as *mut std::ffi::c_void) });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(x: f64) -> CoverRect {
        CoverRect {
            x,
            y: 0.0,
            w: 10.0,
            h: 10.0,
            rounding: 0.0,
            window: 0,
            fill: Fill::Black,
            group: 0,
            flags: 0,
            brightness: 1.0,
        }
    }

    // Global state: the whole scenario is one test so parallel tests don't interfere.
    #[test]
    fn api_scenarios() {
        let _serial = test_lock();
        reset();

        // v1 behaves as before
        nsc_api_add_extra_rect(1, 10.0, 10.0, 100.0, 50.0, -3.0);
        nsc_api_add_extra_rect(1, 0.0, 0.0, 0.0, 50.0, 0.0); // empty, dropped
        nsc_api_add_extra_rect(1, f64::NAN, 0.0, 10.0, 10.0, 0.0); // garbage, dropped
        let m1 = for_monitor(1);
        assert_eq!(m1.len(), 1);
        assert_eq!(m1[0].rounding, 0.0);

        // v2: each client has its own set, another client's clear doesn't touch it
        let a = register("gloview");
        let b = register("other");
        assert!(set_rects(a, 1, &[r(1.0), r(2.0)]));
        assert!(set_rects(b, 1, &[r(3.0)]));
        assert_eq!(for_monitor(1).len(), 4);
        nsc_api_clear_extra_rects(); // v1 clear only clears legacy
        assert_eq!(for_monitor(1).len(), 3);

        // set_rects atomically replaces the set on a monitor, other monitors are untouched
        assert!(set_rects(a, 2, &[r(9.0)]));
        assert!(set_rects(a, 1, &[r(5.0)]));
        let xs: Vec<f64> = for_monitor(1).iter().map(|c| c.x).collect();
        assert!(
            xs.contains(&5.0) && !xs.contains(&1.0) && xs.contains(&3.0),
            "{xs:?}"
        );
        assert_eq!(for_monitor(2).len(), 1);

        // an overlay is a set of rects too, on its monitor only, until the next plain set
        assert!(set_overlay(a, 1, &[r(6.0)]));
        assert!(overlaid(1) && !overlaid(2));
        let xs: Vec<f64> = for_monitor(1).iter().map(|c| c.x).collect();
        assert_eq!(
            (xs.len(), xs.contains(&6.0), xs.contains(&5.0)),
            (2, true, false)
        );
        assert!(set_overlay(a, 1, &[])); // one that shows nothing hidden
        assert!(overlaid(1) && for_monitor(1).len() == 1);
        assert!(set_rects(b, 1, &[r(3.0)])); // another client says nothing about it
        assert!(overlaid(1));
        assert!(set_rects(a, 1, &[r(5.0)]));
        assert!(!overlaid(1));
        assert!(set_overlay(a, 1, &[r(5.0)]) && set_overlay(a, 2, &[r(9.0)]));
        assert!(clear_client(a) && !overlaid(1) && !overlaid(2));
        let gone = register("gone");
        assert!(set_overlay(gone, 1, &[]) && overlaid(1));
        unregister(gone);
        assert!(!overlaid(1) && !set_overlay(gone, 1, &[]) && !overlaid(1));
        assert!(set_rects(a, 1, &[r(5.0)]) && set_rects(a, 2, &[r(9.0)]));

        // it ends with the picture it was said for, the rects do not
        assert!(set_overlay(a, 1, &[r(5.0)]) && set_overlay(a, 2, &[r(9.0)]));
        end_overlays(1);
        assert!(!overlaid(1) && overlaid(2));
        assert_eq!(for_monitor(1).len(), 2);

        // a picture drawn for a capture alone has its own, and leaves the monitor's alone
        redraw_begins(2);
        assert!(!overlaid(2), "nobody has drawn into it yet");
        assert_eq!(for_monitor(2).len(), 1, "covered all the same");
        assert!(set_overlay(b, 2, &[r(7.0), r(8.0)]));
        assert_eq!((overlaid(2), for_monitor(2).len()), (true, 3));
        redraw_ends();
        assert_eq!((overlaid(2), for_monitor(2).len()), (true, 1));
        redraw_ends(); // one too many does nothing
        redraw_begins(1);
        assert!(set_overlay(a, 1, &[]) && overlaid(1));
        redraw_ends();
        assert_eq!((overlaid(1), for_monitor(1).len()), (false, 2));

        // a monitor that is gone takes everything with it
        assert!(set_overlay(a, 4, &[r(1.0)]));
        forget_monitor(4);
        assert!(!overlaid(4) && for_monitor(4).is_empty());
        assert!(set_rects(a, 1, &[r(5.0)]) && set_rects(a, 2, &[r(9.0)]));

        // window cover fill is passed through
        let cover = CRect {
            x: 0.0,
            y: 0.0,
            w: 5.0,
            h: 5.0,
            rounding: 2.0,
            window: 0xdead,
            fill: 1,
        };
        assert!(unsafe { nsc_api_set_rects(a, 3, &cover, 1) });
        let got = for_monitor(3);
        assert_eq!((got[0].fill, got[0].window), (Fill::WindowCover, 0xdead));
        // unknown fill = black
        let odd = CRect { fill: 77, ..cover };
        assert!(unsafe { nsc_api_set_rects(a, 3, &odd, 1) });
        assert_eq!(for_monitor(3)[0].fill, Fill::Black);

        // tiles are an overlay, keep their order, and may be windows, which plain rects may not
        let tile = |fill, brightness| CTile {
            rect: CRect { fill, ..cover },
            group: 4,
            flags: 1,
            brightness,
        };
        let tiles = [tile(1, 0.5), tile(2, f64::NAN), tile(77, 7.0)];
        assert!(unsafe { nsc_api_set_tiles(a, 3, tiles.as_ptr(), 3) } && overlaid(3));
        let got = for_monitor(3);
        let fills: Vec<Fill> = got.iter().map(|t| t.fill).collect();
        assert_eq!(fills, [Fill::WindowCover, Fill::Window, Fill::Black]);
        let light: Vec<f64> = got.iter().map(|t| t.brightness).collect();
        assert_eq!(light, [0.5, 1.0, 1.0]);
        assert_eq!((got[1].group, got[1].flags), (4, 1));
        let plain = CRect { fill: 2, ..cover };
        assert!(unsafe { nsc_api_set_rects(a, 3, &plain, 1) } && !overlaid(3));
        assert_eq!(for_monitor(3)[0].fill, Fill::Black);

        // an unregistered client holds nothing and can't write
        unregister(a);
        assert!(!set_rects(a, 1, &[r(1.0)]));
        assert_eq!(for_monitor(1).len(), 1); // only b is left
        assert!(clear_client(b));
        assert!(for_monitor(1).is_empty());

        // per-client limit
        let c = register("spammer");
        let many = vec![r(1.0); MAX_RECTS_PER_CLIENT + 100];
        assert!(set_rects(c, 1, &many));
        assert_eq!(for_monitor(1).len(), MAX_RECTS_PER_CLIENT);
        assert!(has_any());

        // bogus/overflowing count and NULL+nonzero must be rejected without UB or overread
        assert!(!unsafe { nsc_api_set_rects(c, 1, &cover, usize::MAX) });
        assert!(!unsafe { nsc_api_set_rects(c, 1, std::ptr::null(), usize::MAX) });
        assert!(!unsafe { nsc_api_set_rects(c, 1, std::ptr::null(), 1) });
        assert!(unsafe { nsc_api_set_rects(c, 1, std::ptr::null(), 0) });
        assert!(for_monitor(1).is_empty());
        assert!(!has_any());

        assert_eq!(nsc_api_api_version(), 2);
        assert!(set_rects(c, 1, &[r(1.0)]));
        assert!(has_any());
        reset();
        assert!(!has_any());
        assert!(for_monitor(1).is_empty());
    }

    #[test]
    fn gone_callbacks_fire_once_and_allow_reentry() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static HITS: AtomicUsize = AtomicUsize::new(0);
        let _serial = test_lock();
        unsafe extern "C" fn cb(user: *mut std::ffi::c_void) {
            HITS.fetch_add(1, Ordering::SeqCst);
            // the callback calls our functions: must not deadlock
            nsc_api_unregister_client(user as u64);
        }
        let id = register("gone-test");
        assert!(unsafe { nsc_api_set_gone_callback(id, Some(cb), id as *mut _) });
        assert!(!unsafe { nsc_api_set_gone_callback(999_999, Some(cb), std::ptr::null_mut()) });
        nsc_api_notify_gone();
        nsc_api_notify_gone();
        assert_eq!(HITS.load(Ordering::SeqCst), 1);
    }
}
