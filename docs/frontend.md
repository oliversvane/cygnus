# Frontend Dead Code Report

This report is focused specifically on dead code and dead frontend surface area in the current snapshot. It excludes broader bugs unless they directly look like unused or stale code.

Snapshot note: files may change while this report is being read.

## High-confidence dead code

### 1. The custom tooltip wrapper appears to be unused

The repo still contains a Radix tooltip wrapper component:

- [frontend/src/components/ui/tooltip.tsx](/home/svane/projects/cygnus/frontend/src/components/ui/tooltip.tsx)

But I could not find any imports of it anywhere in `frontend/src`.

Impact:

- dead UI component file
- dead maintenance surface

Recommendation:

- delete `frontend/src/components/ui/tooltip.tsx` if the design system is not using it

### 2. `@radix-ui/react-tooltip` is likely now an unused dependency

The dependency is still declared in:

- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:29)

But the only matching source file is the unused wrapper above:

- [frontend/src/components/ui/tooltip.tsx](/home/svane/projects/cygnus/frontend/src/components/ui/tooltip.tsx)

There are no live imports of that wrapper in the app.

Impact:

- dead dependency weight
- extra install surface for no current product value

Recommendation:

- remove `@radix-ui/react-tooltip` together with the unused wrapper if you are not about to use it

### 3. `@radix-ui/react-toast` also appears unused

The dependency is still declared in:

- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:28)

But the app is using `sonner` for toasts instead:

- [frontend/src/App.tsx](/home/svane/projects/cygnus/frontend/src/App.tsx:2)
- multiple `toast` imports found from `sonner`

I did not find any direct frontend usage of `@radix-ui/react-toast`.

Impact:

- dead dependency weight

Recommendation:

- remove `@radix-ui/react-toast` if it is no longer part of the UI direction

### 4. The Tiptap editor dependency set appears completely unused

These dependencies are still declared:

- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:33)
- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:34)
- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:35)
- [frontend/package.json](/home/svane/projects/cygnus/frontend/package.json:36)

But I could not find active frontend usage of:

- `@tiptap/react`
- `@tiptap/extension-mention`
- `@tiptap/extension-placeholder`
- `@tiptap/starter-kit`
- `useEditor`
- `EditorContent`
- `StarterKit`

Impact:

- dead dependency weight
- misleading signal that a rich editor is active when it is not

Recommendation:

- remove the Tiptap packages if that editor migration has been abandoned or deferred

## Medium-confidence dead/stale frontend surface

### 5. `digest_enabled` is still carried through the frontend contract, but not the UI

The notification hooks still expose and send `digest_enabled`:

- [frontend/src/hooks/useNotifications.ts](/home/svane/projects/cygnus/frontend/src/hooks/useNotifications.ts:29)
- [frontend/src/hooks/useNotifications.ts](/home/svane/projects/cygnus/frontend/src/hooks/useNotifications.ts:48)

But the notification preferences page only renders simple enabled/disabled checkboxes:

- [frontend/src/pages/settings/NotificationPrefsPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/settings/NotificationPrefsPage.tsx:67)

Impact:

- dead frontend contract field
- makes the frontend API shape look richer than the product UI actually is

Recommendation:

- either remove `digest_enabled` from the active frontend contract, or implement the corresponding UI

### 6. `MyWorkPage` still passes and receives an intentionally unused prop

`ProjectGroup` still accepts `workspaceSlug`, but the prop is discarded:

- [frontend/src/pages/workspace/MyWorkPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/workspace/MyWorkPage.tsx:153)

The prop is still passed from the parent:

- [frontend/src/pages/workspace/MyWorkPage.tsx](/home/svane/projects/cygnus/frontend/src/pages/workspace/MyWorkPage.tsx:139)

Impact:

- minor dead prop wiring
- low severity, but still leftover noise

Recommendation:

- stop passing `workspaceSlug` into `ProjectGroup` if the child does not need it

## Notes

A few earlier frontend leftovers appear to have already been cleaned up in the current snapshot:

- the old dead `TodayLine` helper in `ProjectTimelinePage` is gone
- the stale extra vars in `NotificationsPage` are gone
- some earlier unused imports in cards/forms have already been removed

That is a good sign. The remaining frontend dead code is now mostly:

- unused dependencies
- one unused shared UI file
- one stale preference field
- a few small leftover props/contracts

## Suggested cleanup order

1. Remove the unused tooltip wrapper and `@radix-ui/react-tooltip`.
2. Remove `@radix-ui/react-toast` if `sonner` is the permanent toast solution.
3. Remove the unused Tiptap packages if there is no near-term editor plan.
4. Simplify the notification preference hook contract around `digest_enabled`.
5. Remove the unused `workspaceSlug` prop from `MyWorkPage` → `ProjectGroup`.
