//! Modal controls for one address or one model. Only typed edits leave AppKit.

use objc2::MainThreadOnly;
use objc2_app_kit::{
    NSAlert, NSAlertFirstButtonReturn, NSAlertSecondButtonReturn, NSAlertThirdButtonReturn,
    NSApplication, NSPasteboard, NSTextField, NSView,
};
use objc2_foundation::{ns_string, MainThreadMarker, NSPoint, NSRect, NSSize, NSString};

use crate::config::{Change, Edit, Model};

pub(super) fn copy(value: &str) {
    let board = NSPasteboard::generalPasteboard();
    board.clearContents();
    board.setString_forType(
        &NSString::from_str(value),
        ns_string!("public.utf8-plain-text"),
    );
}

pub(super) fn dialog(mtm: MainThreadMarker, change: &Change, error: Option<&str>) -> Option<Edit> {
    let running = change.pid.is_some();
    let config = &change.document.config;
    let alert = NSAlert::new(mtm);
    let frame = |y, height| NSRect::new(NSPoint::new(0.0, y), NSSize::new(420.0, height));
    let field = |y, placeholder: &str, value: &str| {
        let input = NSTextField::initWithFrame(NSTextField::alloc(mtm), frame(y, 24.0));
        input.setPlaceholderString(Some(&NSString::from_str(placeholder)));
        input.setStringValue(&NSString::from_str(value));
        input
    };
    NSApplication::sharedApplication(mtm).activate();
    if let Edit::Listen(listen) = &change.edit {
        alert.setMessageText(ns_string!("Listen Address ↻"));
        let hint = error
            .unwrap_or("Enter an absolute socket path or IP:port. TCP requires SARAGOSSA_API_KEY.");
        alert.setInformativeText(&NSString::from_str(&format!(
            "{hint}\nA non-loopback IP exposes the API over plain HTTP."
        )));
        let address = field(0.0, "/path/to/serve.sock or 127.0.0.1:8081", listen);
        alert.setAccessoryView(Some(&address));
        alert.addButtonWithTitle(if running {
            ns_string!("Save & Restart ↻")
        } else {
            ns_string!("Save")
        });
        alert.addButtonWithTitle(ns_string!("Cancel"));
        return (alert.runModal() == NSAlertFirstButtonReturn)
            .then(|| Edit::Listen(address.stringValue().to_string()));
    }
    let Edit::Model(index, model) = &change.edit else {
        return None;
    };
    alert.setMessageText(if index.is_some() {
        ns_string!("Edit Model")
    } else {
        ns_string!("Add Model")
    });
    alert.setInformativeText(&NSString::from_str(error.unwrap_or(
        "Enter a unique ID and a local model directory containing config.json.",
    )));
    let panel = NSView::initWithFrame(NSView::alloc(mtm), frame(0.0, 58.0));
    let id = field(34.0, "Model ID", &model.id);
    let path = field(0.0, "Model directory", &model.path);
    panel.addSubview(&id);
    panel.addSubview(&path);
    alert.setAccessoryView(Some(&panel));
    alert.addButtonWithTitle(if running {
        ns_string!("Save & Reload")
    } else {
        ns_string!("Save")
    });
    alert.addButtonWithTitle(ns_string!("Cancel"));
    if index.is_some() && config.models.len() > 1 {
        alert.addButtonWithTitle(ns_string!("Remove"));
    }
    loop {
        match alert.runModal() {
            button if button == NSAlertFirstButtonReturn => {
                return Some(Edit::Model(
                    *index,
                    Model {
                        id: id.stringValue().to_string(),
                        path: path.stringValue().to_string(),
                    },
                ))
            }
            button if button == NSAlertThirdButtonReturn => {
                let i = (*index)?;
                let name = &config.models.get(i)?.id;
                let confirm = NSAlert::new(mtm);
                confirm.setMessageText(&NSString::from_str(&format!(
                    "Remove {name} from the configuration?"
                )));
                confirm.setInformativeText(ns_string!("The model files will stay on disk."));
                confirm.addButtonWithTitle(ns_string!("Cancel"));
                confirm.addButtonWithTitle(ns_string!("Remove"));
                if confirm.runModal() == NSAlertSecondButtonReturn {
                    return Some(Edit::Remove(i));
                }
            }
            _ => return None,
        }
    }
}
