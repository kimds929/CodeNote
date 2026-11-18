# Coil Map Zoom Elements

## Status
- Output archetype: contained interactive coil-map preview and implementation brief.
- Route: light, confirmed by the user; amended plan finalized for true-scale ellipses with minimum screen size.
- Scope: refine the map; app integration is a separate implementation step.

## Confirmed elements
- Wheel zoom while hovering over the map, automatic ticks, and a reset-to-original-scale button.
- Zoom is centered at the mouse position; ordinary dragging now draws a rectangle filter instead of panning.
- Drag release applies the rectangle; excluded dots are gray and the table shows only matching defects.
- Rectangle and existing column filters combine with AND; clearing the rectangle restores the pre-drag table state.
- A map click while the rectangle is active restores the pre-drag table state and consumes the click before normal dot selection.
- Wheel zoom and zoom reset remain available; store rectangle bounds in physical map coordinates.
- Selecting another defect in the same map identity retains zoom and moves to the selected defect.
- Include a grid toggle, initially ON.
- While the map has focus after click or Tab, holding Space temporarily inverts the grid.
- Space release, focus loss, or window deactivation restores the base grid setting; repeated keydown does not toggle repeatedly.
- Clicking a map dot selects and scrolls to its defect-table row and requests the corresponding image.
- Response speed is a required acceptance concern.
- Selecting a map dot excluded by table filters preserves filters and temporarily includes the clicked row.
- Temporary rows use a light-gray background and gray text; filter-excluded dots are gray.
- Overlapping dots are selected cyclically by repeated clicks, without a candidate menu.
- Keep only the currently selected filter-excluded row; remove it on another selection.
- Insert the temporary row into the existing full order without reranking.
- Keyboard navigation and prefetch follow the visible order including the temporary row.
- The first overlapping-dot selection uses the nearest point; subsequent clicks in the same region cycle by the current full table order.
- Reset the overlap cycle on a changed click region or map/filter/order identity and show a current/total indicator.
- Keep the four selected-defect distance values: WS, DS, Head, and Tail.
- Remove the separate coil-width and coil-length text headings.
- Use smaller defect dots with thin gray outlines and more transparent red position guides.
- Rating colors: 1 skyblue, 2 mediumseagreen, 3 darkgoldenrod, 4 tomato, 5 purple.
- Replace normal circle markers with 2D ellipses using defect width horizontally and defect length vertically.
- Ellipses use map-scale physical dimensions and grow with zoom, with a minimum visible size per axis.
- Add rating-number annotations; hide overlapping annotations and expose them on zoom/hover.
- Keep filter-excluded points gray and the selected point's additional red ring.

## Existing constraints retained
- Horizontal units: mm, measured from WS; vertical units: m, measured from Head.
- DS uses the stored source value; never infer it as width minus WS.
- The map includes the entire active coil/timestamp/surface/group, independent of table filters.
- Invalid coordinates must not be silently clamped into valid defect positions.
- Keep existing image selection, ROI behavior, authentication, and caching intact.

## Recommended preview behavior (not yet confirmed)
- Proposed operational zoom range: 1x to 1000x; old preview limits are not the final implementation range.
- Proposed minimum horizontal/vertical ellipse diameter: 3px each.
- Ellipse dimensions are max(projected physical diameter at current zoom, minimum screen diameter); stroke widths and labels stay fixed in screen pixels.
- A changed map identity resets to full view (recommended); same-map row selection behavior is confirmed above.
- Distance labels that cannot fit inside the viewport move to the map's lower summary area.
- Map-originated selection keeps keyboard focus on the map, despite scrolling the table.
- Reuse the table selection request queue and image authentication/cache for map selection.
- Keep local zoom, rectangle preview, Space, grid, hit testing, and selection highlighting separate from image network latency.
- Rectangle apply/clear commits state once each; pointer movement sends no server filter events.
- Snapshot pre-drag filters/order/selection/temporary-row/scroll without duplicating the source frame.
- Recompute filter membership and hit-test indexes only when their underlying data/state changes.

## Acceptance cues
- Wheel zoom updates ticks immediately without server or authentication requests.
- Reset restores the full width/length extent.
- Grid changes do not change data, selected defect, or the viewport.
- At narrow widths, labels and controls fit without overlap.
- Local interaction target: <=100 ms under the agreed test workload; report measured results instead of promising image network latency.
- Rapid map selections must never display an older image as the current defect.

## Open decisions
- No required functional decisions remain; true map-scale ellipses with minimum-size compensation are confirmed.
- Current app labels both defect length and width in mm; implementation must verify units before true-scale conversion.
- Identity reset and zoom bounds use visible implementation defaults.
- During overlapping-dot cycles, preserve the viewport so consecutive clicks retain their hit region; table/keyboard selection retains automatic recentering.
