import { useRef, useState, type PointerEvent } from "react";

export function useFloatingWindow(initialPosition: () => { x: number; y: number }) {
  const windowRef = useRef<HTMLElement>(null);
  const [position, setPosition] = useState(initialPosition);
  const drag = useRef<{ pointerId: number; x: number; y: number; left: number; top: number } | null>(null);

  function stop(event: PointerEvent<HTMLElement>) {
    if (drag.current?.pointerId === event.pointerId) drag.current = null;
  }

  return {
    windowRef,
    style: { left: position.x, top: position.y },
    headerDrag: {
      onPointerDown(event: PointerEvent<HTMLElement>) {
        if (event.button !== 0 || (event.target instanceof Element &&
          event.target.closest("button, input, select, textarea"))) return;
        const bounds = windowRef.current?.getBoundingClientRect();
        if (!bounds) return;
        drag.current = { pointerId: event.pointerId, x: event.clientX, y: event.clientY,
          left: bounds.left, top: bounds.top };
        event.currentTarget.setPointerCapture(event.pointerId);
        event.preventDefault();
      },
      onPointerMove(event: PointerEvent<HTMLElement>) {
        const start = drag.current;
        const panel = windowRef.current;
        if (!start || !panel || start.pointerId !== event.pointerId) return;
        setPosition({
          x: Math.max(0, Math.min(window.innerWidth - panel.offsetWidth, start.left + event.clientX - start.x)),
          y: Math.max(0, Math.min(window.innerHeight - panel.offsetHeight, start.top + event.clientY - start.y)),
        });
      },
      onPointerUp: stop,
      onPointerCancel: stop,
      onLostPointerCapture: stop,
    },
  };
}
