//! AppKit stays on the main thread. The worker does all socket and process I/O.

use std::cell::{Cell, RefCell};
use std::io;
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2::{define_class, msg_send, sel, DefinedClass, MainThreadOnly};
use objc2_app_kit::{
    NSApplication, NSApplicationActivationPolicy, NSMenu, NSMenuDelegate, NSMenuItem, NSStatusBar,
    NSStatusBarButton, NSVariableStatusItemLength,
};
use objc2_foundation::{
    ns_string, MainThreadMarker, NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes,
    NSString, NSTimer,
};

use crate::admin_protocol::PROFILES;
use crate::config::Change;
mod editor;
use crate::supervisor::{Action, Supervisor, View, SHARES};

const INITIAL_REPLY_DELAY: f64 = 0.03;
const RETRY_REPLY_DELAY: f64 = 0.05;

struct MenuState {
    commands: Sender<(Action, Option<Change>)>,
    replies: Receiver<View>,
    timer: RefCell<Option<Retained<NSTimer>>>,
    pending: Cell<usize>,
    open: Cell<bool>,
    view: RefCell<View>,
    button: Retained<NSStatusBarButton>,
    headline: Retained<NSMenuItem>,
    detail: Retained<NSMenuItem>,
    profile: Retained<NSMenuItem>,
    models: Retained<NSMenu>,
    edit_models: Retained<NSMenu>,
    model_rows: RefCell<Vec<(String, bool)>>,
    edit_rows: RefCell<Vec<(String, bool)>>,
    actions: RefCell<Vec<(Retained<NSMenuItem>, Action)>>,
}

define_class!(
    // SAFETY: NSObject permits subclassing and all AppKit references remain on the main thread.
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[ivars = MenuState]
    struct Delegate;

    // SAFETY: NSObjectProtocol has no additional requirements.
    unsafe impl NSObjectProtocol for Delegate {}

    // SAFETY: AppKit calls these NSMenuDelegate methods on the main thread with a live menu.
    unsafe impl NSMenuDelegate for Delegate {
        #[unsafe(method(menuWillOpen:))]
        fn opened(&self, _: &NSMenu) {
            self.ivars().open.set(true);
            self.request(Action::Refresh);
        }

        #[unsafe(method(menuDidClose:))]
        fn closed(&self, _: &NSMenu) {
            self.ivars().open.set(false);
            if self.ivars().pending.get() == 0 {
                self.schedule(self.ivars().view.borrow().interval(false));
            }
        }
    }

    impl Delegate {
        #[unsafe(method(selectAction:))]
        fn select(&self, sender: &NSMenuItem) {
            let action = self.ivars().actions.borrow().get(sender.tag() as usize).map(|(_, action)| *action);
            if let Some(action) = action {
                self.select_action(action);
            }
        }

        #[unsafe(method(editModel:))]
        fn edit_model(&self, sender: &NSMenuItem) {
            self.select_action(Action::EditModel(Some(sender.tag() as usize)));
        }

        #[unsafe(method(tick:))]
        fn tick(&self, _: &NSTimer) {
            let state = self.ivars();
            if state.pending.get() == 0 {
                self.request(Action::Refresh);
                return;
            }
            while state.pending.get() != 0 {
                match state.replies.try_recv() {
                    Ok(view) => {
                        state.pending.set(state.pending.get() - 1);
                        state.view.replace(view);
                    }
                    Err(TryRecvError::Empty) => {
                        self.schedule(RETRY_REPLY_DELAY);
                        return;
                    }
                    Err(TryRecvError::Disconnected) => {
                        self.worker_unavailable();
                        return;
                    }
                }
            }
            let view = state.view.borrow();
            self.render(&view);
            self.schedule(view.interval(state.open.get()));
        }
    }
);

impl Delegate {
    fn worker_unavailable(&self) {
        let state = self.ivars();
        if let Some(timer) = state.timer.take() {
            timer.invalidate();
        }
        state.pending.set(0);
        state.button.setTitle(ns_string!("Saragossa · Error"));
        state
            .headline
            .setTitle(ns_string!("Server worker unavailable"));
        state
            .detail
            .setTitle(ns_string!("Quit and reopen Saragossa Menu"));
        state.profile.setEnabled(false);
        state.edit_models.removeAllItems();
        for (item, _) in state.actions.borrow().iter() {
            item.setEnabled(false);
        }
    }

    fn select_action(&self, action: Action) {
        let state = self.ivars();
        if !state.view.borrow().enabled(action) {
            return;
        }
        match action {
            Action::CopyListen => editor::copy(&state.view.borrow().listen),
            Action::EditListen | Action::EditModel(_) => {
                // AppKit runs a nested event loop during the alert. Release the
                // view borrow before entering it and check the revision on save.
                let (document, pid, listen) = {
                    let view = state.view.borrow();
                    (
                        view.document.clone(),
                        view.status.as_ref().map(|s| s.pid),
                        view.listen.clone(),
                    )
                };
                if let Some(document) = document {
                    if let Some(edit) =
                        editor::dialog(self.mtm(), action, &document.config, &listen, pid.is_some())
                    {
                        self.send(
                            action,
                            Some(Change {
                                document,
                                pid,
                                edit,
                            }),
                        );
                    }
                }
            }
            _ => self.request(action),
        }
    }

    fn request(&self, action: Action) {
        self.send(action, None);
    }

    fn send(&self, action: Action, edit: Option<Change>) {
        let state = self.ivars();
        if action == Action::Refresh && state.pending.get() != 0 {
            return;
        }
        if state.commands.send((action, edit)).is_ok() {
            state.pending.set(state.pending.get() + 1);
            // Wait briefly for this exchange only. No UI wakeups between polls.
            self.schedule(INITIAL_REPLY_DELAY);
        } else {
            self.worker_unavailable();
        }
    }

    #[expect(unsafe_code, reason = "schedule the delegate's one-shot AppKit timer")]
    fn schedule(&self, seconds: f64) {
        if let Some(timer) = self.ivars().timer.take() {
            timer.invalidate();
        }
        // SAFETY: the one-shot timer retains this delegate and calls tick: with a live
        // NSTimer on the main loop, including while AppKit is tracking the menu.
        let timer = unsafe {
            let timer = NSTimer::timerWithTimeInterval_target_selector_userInfo_repeats(
                seconds,
                self,
                sel!(tick:),
                None,
                false,
            );
            NSRunLoop::mainRunLoop().addTimer_forMode(&timer, NSRunLoopCommonModes);
            timer
        };
        self.ivars().timer.replace(Some(timer));
    }

    #[expect(unsafe_code, reason = "bind the delegate selector to a menu item")]
    fn item(&self, menu: &NSMenu, title: &str, action: Action) {
        let item = NSMenuItem::new(self.mtm());
        item.setTitle(&NSString::from_str(title));
        let mut actions = self.ivars().actions.borrow_mut();
        item.setTag(actions.len() as isize);
        // SAFETY: the delegate outlives the menu and selectAction: accepts a menu item.
        unsafe {
            item.setTarget(Some(self));
            item.setAction(Some(sel!(selectAction:)));
        }
        menu.addItem(&item);
        actions.push((item, action));
    }

    #[expect(unsafe_code, reason = "bind Quit to the application selector")]
    fn install(&self, menu: &NSMenu, app: &NSApplication) {
        let mtm = self.mtm();
        menu.setAutoenablesItems(false);
        menu.setDelegate(Some(ProtocolObject::from_ref(self)));
        for row in [&self.ivars().headline, &self.ivars().detail] {
            row.setEnabled(false);
            menu.addItem(row);
        }
        let models = NSMenuItem::new(mtm);
        models.setTitle(ns_string!("Models"));
        models.setSubmenu(Some(&self.ivars().models));
        self.ivars().models.setAutoenablesItems(false);
        menu.addItem(&models);
        self.item(menu, "Copy Address", Action::CopyListen);
        self.item(menu, "Ouvrir le monitoring", Action::Monitoring);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        for share in SHARES {
            self.item(menu, &format!("GPU {share}%"), Action::Share(share));
        }
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        let profile = NSMenu::new(mtm);
        profile.setAutoenablesItems(false);
        self.ivars().profile.setSubmenu(Some(&profile));
        menu.addItem(&self.ivars().profile);
        for preset in PROFILES {
            self.item(&profile, preset, Action::Profile(preset));
        }
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        self.item(menu, "Start", Action::Start);
        self.item(menu, "Stop", Action::Stop);
        self.item(menu, "Restart", Action::Restart);
        let config = NSMenu::new(mtm);
        config.setAutoenablesItems(false);
        let settings = NSMenuItem::new(mtm);
        settings.setTitle(ns_string!("Configuration"));
        settings.setSubmenu(Some(&config));
        menu.addItem(&settings);
        self.item(&config, "Listen Address… ↻", Action::EditListen);
        self.item(&config, "Add Model…", Action::EditModel(None));
        let edit = NSMenuItem::new(mtm);
        edit.setTitle(ns_string!("Edit or Remove Model"));
        edit.setSubmenu(Some(&self.ivars().edit_models));
        self.ivars().edit_models.setAutoenablesItems(false);
        config.addItem(&edit);
        config.addItem(&NSMenuItem::separatorItem(mtm));
        self.item(&config, "Open Configuration…", Action::OpenConfig);
        menu.addItem(&NSMenuItem::separatorItem(mtm));
        let quit = NSMenuItem::new(mtm);
        quit.setTitle(ns_string!("Quit Saragossa Menu"));
        quit.setKeyEquivalent(ns_string!("q"));
        // SAFETY: the shared application lives for the process and implements terminate:.
        unsafe {
            quit.setTarget(Some(app));
            quit.setAction(Some(sel!(terminate:)));
        }
        menu.addItem(&quit);
        self.render(&View::default());
        self.request(Action::Refresh);
    }

    #[expect(unsafe_code, reason = "bind the model editor to its menu item")]
    fn rows(&self, rows: Vec<(String, bool)>, edit: bool) {
        let state = self.ivars();
        let (menu, previous) = if edit {
            (&state.edit_models, &state.edit_rows)
        } else {
            (&state.models, &state.model_rows)
        };
        if *previous.borrow() == rows {
            return;
        }
        menu.removeAllItems();
        for (index, (title, enabled)) in rows.iter().enumerate() {
            let item = NSMenuItem::new(self.mtm());
            item.setTitle(&NSString::from_str(title));
            item.setEnabled(*enabled);
            if edit {
                item.setTag(index as isize);
                // SAFETY: this delegate lives as long as the menu and editModel: takes its sender.
                unsafe {
                    item.setTarget(Some(self));
                    item.setAction(Some(sel!(editModel:)));
                }
            }
            menu.addItem(&item);
        }
        previous.replace(rows);
    }

    fn render(&self, view: &View) {
        self.rows(view.model_rows(), false);
        let editable = view.enabled(Action::EditModel(None));
        let edits = view
            .document
            .iter()
            .flat_map(|d| &d.config.models)
            .map(|m| (format!("{}…", m.id), editable))
            .collect();
        self.rows(edits, true);
        self.ivars()
            .button
            .setTitle(&NSString::from_str(view.title()));
        self.ivars().profile.setTitle(if view.can_start {
            ns_string!("Profile for Next Start")
        } else {
            ns_string!("Profile (Restart)")
        });
        self.ivars().profile.setEnabled(view.can_select_profile());
        let status = view.status.as_ref();
        let (headline, detail) = if let Some(s) = status {
            let model = s.loaded_model.as_deref().unwrap_or("No model loaded");
            let title = match &s.last_generation {
                Some(last) => {
                    let rate = last.tok_s.map_or_else(|| "—".into(), |n| format!("{n:.1}"));
                    let label = if Some(&last.model) == s.loaded_model.as_ref() {
                        model.to_owned()
                    } else {
                        format!("{model} · Last: {}", last.model)
                    };
                    format!("{label} · {rate} tok/s · {}", last.badge)
                }
                None => model.to_owned(),
            };
            let ownership = if view.owned { "" } else { " · External" };
            (
                title,
                format!(
                    "{} · GPU {}% ({}% effective){ownership}",
                    s.profile, s.gpu_share.requested, s.gpu_share.effective
                ),
            )
        } else if view.owned {
            ("Starting serve…".into(), String::new())
        } else if view.can_start {
            (
                "Serve stopped".into(),
                view.selected_profile.map_or_else(
                    || "Start to load the configuration".into(),
                    |profile| format!("Next profile · {profile}"),
                ),
            )
        } else {
            ("Serve unavailable".into(), String::new())
        };
        self.ivars()
            .headline
            .setTitle(&NSString::from_str(&headline));
        self.ivars().detail.setTitle(&NSString::from_str(
            view.message.as_deref().unwrap_or(&detail),
        ));
        for (item, action) in self.ivars().actions.borrow().iter() {
            let checked = match *action {
                Action::Share(value) => status.is_some_and(|s| s.gpu_share.requested == value),
                Action::Profile(profile) => status
                    .map_or(view.selected_profile == Some(profile), |s| {
                        s.profile == profile
                    }),
                Action::CopyListen => {
                    item.setTitle(&NSString::from_str(&format!(
                        "Copy Address · {}",
                        view.listen
                    )));
                    false
                }
                _ => false,
            };
            item.setEnabled(view.enabled(*action));
            item.setState(isize::from(checked));
        }
    }
}

#[expect(
    unsafe_code,
    reason = "initialize the AppKit delegate after setting its ivars"
)]
pub fn run(mut supervisor: Supervisor) -> io::Result<()> {
    let mtm = MainThreadMarker::new().ok_or_else(|| io::Error::other("expected main thread"))?;
    let (commands, inbox) = channel();
    let (outbox, replies) = channel();
    std::thread::Builder::new()
        .name("menu-worker".into())
        .spawn(move || {
            for (action, edit) in inbox {
                let view = match edit {
                    Some(change) => supervisor.edit(change),
                    None => supervisor.update(action),
                };
                if outbox.send(view).is_err() {
                    break;
                }
            }
        })?;
    autoreleasepool(|_| {
        let app = NSApplication::sharedApplication(mtm);
        if !app.setActivationPolicy(NSApplicationActivationPolicy::Accessory) {
            return Err(io::Error::other(
                "could not set accessory activation policy",
            ));
        }
        let status =
            NSStatusBar::systemStatusBar().statusItemWithLength(NSVariableStatusItemLength);
        let button = status
            .button(mtm)
            .ok_or_else(|| io::Error::other("missing status button"))?;
        let menu = NSMenu::new(mtm);
        let this = Delegate::alloc(mtm).set_ivars(MenuState {
            commands,
            replies,
            timer: RefCell::default(),
            pending: Cell::new(0),
            open: Cell::new(false),
            view: RefCell::default(),
            button,
            headline: NSMenuItem::new(mtm),
            detail: NSMenuItem::new(mtm),
            profile: NSMenuItem::new(mtm),
            models: NSMenu::new(mtm),
            edit_models: NSMenu::new(mtm),
            model_rows: RefCell::default(),
            edit_rows: RefCell::default(),
            actions: RefCell::default(),
        });
        // SAFETY: all ivars are initialized. NSObject init consumes this allocation exactly once.
        let delegate: Retained<Delegate> = unsafe { msg_send![super(this), init] };
        delegate.install(&menu, &app);
        status.setMenu(Some(&menu));
        app.run();
        Ok(())
    })
}
