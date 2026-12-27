"""OpenUSD bounds for RTX viewport framing."""

from viewport_bounds import compute_selection_bounds, compute_visible_geometry_bounds


class ViewportFramer:
    @staticmethod
    def compute_camera_bounds(stage, selection_path, time_code):
        """Return a world-space camera anchor and radius, or None for empty bounds."""
        bounds = (
            compute_selection_bounds(stage, selection_path if isinstance(selection_path, list) else [selection_path], time_code)
            if selection_path else compute_visible_geometry_bounds(stage, time_code)
        )
        if bounds is None or bounds.IsEmpty():
            return None
        return bounds.GetMidpoint(), max(bounds.GetSize().GetLength() * 0.5, 0.001)
