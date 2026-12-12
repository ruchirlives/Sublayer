import { useState } from "react";

export function PrimSelectionTable({ values, onChange, disabled, single, validate, isPattern, maxRows }: {
  values: string[];
  onChange: (values: string[]) => void;
  disabled?: boolean;
  single?: boolean;
  // Lists with schema or instance restrictions can leave entry to the browser.
  validate?: (value: string) => string | undefined;
  isPattern?: (value: string) => boolean;
  maxRows?: number;
}) {
  const [draft, setDraft] = useState("");
  const [error, setError] = useState("");

  function save(raw: string, index?: number) {
    const value = raw.trim();
    const message = !value ? "Enter a prim path or pattern." : validate?.(value);
    if (message || values.some((item, row) => row !== index && item === value)) {
      setError(message || "This selection already exists.");
      return false;
    }
    setError("");
    onChange(single ? [value] : index === undefined ? [...values, value]
      : values.map((item, row) => row === index ? value : item));
    return true;
  }

  const canAdd = (!single || !values.length) && (maxRows === undefined || values.length < maxRows);
  return <div className="prim-selection-table">
    {validate && canAdd && <div className="handoff-search">
      <input aria-label="New prim selection" placeholder="/Scene/Body or *Body*" value={draft} disabled={disabled}
        onChange={event => setDraft(event.target.value)}
        onKeyDown={event => {
          if (event.key !== "Enter") return;
          event.preventDefault();
          if (save(draft)) setDraft("");
        }} />
      <button type="button" disabled={disabled || !draft.trim()} onClick={() => {
        if (save(draft)) setDraft("");
      }}>Add</button>
    </div>}
    {(validate || !!values.length) && <table aria-label="Prim selections">
      <thead><tr><th scope="col">Path or pattern</th><th scope="col">Remove</th></tr></thead>
      <tbody>{!values.length && <tr><td colSpan={2}>No prims selected.</td></tr>}{values.map((value, index) => <tr key={`${index}:${value}`}>
        <td>{validate ? <input aria-label={`Edit selection ${index + 1}`} title={value} defaultValue={value} disabled={disabled}
          onBlur={event => {
            if (event.currentTarget.value.trim() !== value && !save(event.currentTarget.value, index)) {
              event.currentTarget.value = value;
            } else {
              event.currentTarget.value = event.currentTarget.value.trim();
            }
          }}
          onKeyDown={event => {
            if (event.key === "Enter") { event.preventDefault(); event.currentTarget.blur(); }
          }} /> : <span title={value}>{value}</span>}
          {isPattern?.(value) && <small>Pattern</small>}
        </td>
        <td><button type="button" disabled={disabled} aria-label={`Remove ${value}`} onClick={() => {
          setError("");
          onChange(values.filter((_, row) => row !== index));
        }}>×</button></td>
      </tr>)}</tbody>
    </table>}
    {error && <p role="alert">{error}</p>}
  </div>;
}
