import { useState } from "react";
import { Check, Copy, LogOut, Pencil } from "lucide-react";

const colors = {
  Blue: "#224af4",
  Teal: "#087568",
  Violet: "#7043b5",
  Berry: "#ac345a",
  Slate: "#45516b",
};
type Color = keyof typeof colors;
type Profile = { name: string; color: Color };
const initial: Profile = { name: "", color: "Blue" };

function readProfile(key: string): Profile {
  try {
    const saved = JSON.parse(localStorage.getItem(key) || "null");
    if (
      typeof saved?.name === "string" &&
      typeof saved.color === "string" &&
      Object.hasOwn(colors, saved.color)
    )
      return { name: saved.name.slice(0, 50), color: saved.color };
  } catch {
    // A blocked or unreadable preference must not prevent account access.
  }
  return initial;
}

function AccountId({ id }: { id: string }) {
  const [status, setStatus] = useState("");
  async function copyId() {
    try {
      await navigator.clipboard.writeText(id);
      setStatus("Copied");
    } catch {
      setStatus("Select the ID to copy it manually.");
    }
  }
  return (
    <div className="ac-id">
      <label htmlFor="account-id">Account ID</label>
      <div className="ac-field">
        <output id="account-id">{id}</output>
        <button
          type="button"
          onClick={() => void copyId()}
          aria-label="Copy account ID"
          title="Copy account ID"
        >
          {status === "Copied" ? <Check size={18} /> : <Copy size={17} />}
        </button>
      </div>
      {status && (
        <p className="ac-note" role="status">
          {status}
        </p>
      )}
    </div>
  );
}

export function AccountProfile({
  id,
  email,
  pending,
  onSignOut,
}: {
  id: string;
  email: string | null;
  pending: boolean;
  onSignOut: () => void;
}) {
  const key = "sentilliq.profile." + id;
  const [saved, setSaved] = useState(() => readProfile(key));
  const [draft, setDraft] = useState(saved);
  const [editing, setEditing] = useState(false);
  const [message, setMessage] = useState("");
  const shown = editing ? draft : saved;
  const initials = (shown.name.trim() || email?.split("@")[0] || "U")
    .split(/[\s._-]+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => Array.from(part)[0])
    .join("")
    .toUpperCase();
  function save(profile: Profile) {
    try {
      if (profile === initial) localStorage.removeItem(key);
      else localStorage.setItem(key, JSON.stringify(profile));
      setSaved(profile);
      setEditing(false);
      setMessage(
        profile === initial
          ? "Profile reset."
          : "Profile saved in this browser.",
      );
    } catch {
      setMessage("Browser storage is unavailable. Changes couldn’t be saved.");
    }
  }
  return (
    <section aria-labelledby="ac-profile-title" className="ac-card ac-profile">
      <div className="ac-cover" />
      <div className="ac-profile-body">
        <div className="ac-identity">
          <span
            className="ac-initials"
            style={{ backgroundColor: colors[shown.color] }}
            aria-hidden="true"
          >
            {initials}
          </span>
          <div className="ac-online">Signed in</div>
        </div>
        <div>
          <h2 id="ac-profile-title" dir="auto">
            {shown.name.trim() || "Profile"}
          </h2>
          {email && <p className="ac-address">{email}</p>}
        </div>
        {editing ? (
          <form
            className="ac-editor"
            onSubmit={(event) => {
              event.preventDefault();
              save({ ...draft, name: draft.name.trim() });
            }}
          >
            <label>
              Display name
              <input
                autoFocus
                value={draft.name}
                maxLength={50}
                placeholder="Your name"
                autoComplete="off"
                onChange={(e) => setDraft({ ...draft, name: e.target.value })}
              />
            </label>
            <fieldset>
              <legend>Avatar color</legend>
              <div className="ac-colors">
                {(Object.keys(colors) as Color[]).map((color) => (
                  <button
                    key={color}
                    type="button"
                    style={{ backgroundColor: colors[color] }}
                    title={color}
                    aria-label={color}
                    aria-pressed={draft.color === color}
                    onClick={() => setDraft({ ...draft, color })}
                  >
                    {draft.color === color && <Check size={17} />}
                  </button>
                ))}
              </div>
            </fieldset>
            <p className="ac-note">
              Only visible in this browser. Your teammates see your account
              email.
            </p>
            <div className="ac-buttons">
              <button type="submit" className="ac-primary">
                Save changes
              </button>
              <button
                type="button"
                className="ac-text"
                onClick={() => {
                  setEditing(false);
                  setMessage("");
                }}
              >
                Cancel
              </button>
            </div>
            {(saved.name || saved.color !== initial.color) && (
              <button
                type="button"
                className="ac-text"
                onClick={() => save(initial)}
              >
                Reset local profile
              </button>
            )}
          </form>
        ) : (
          <button
            type="button"
            className="ac-secondary"
            onClick={() => {
              setDraft(saved);
              setEditing(true);
              setMessage("");
            }}
          >
            <Pencil size={15} />
            Edit profile
          </button>
        )}
        {message && (
          <p role="status" className="ac-note">
            {message}
          </p>
        )}
        <AccountId id={id} />
        <button
          type="button"
          className="ac-signout"
          disabled={pending}
          onClick={onSignOut}
        >
          <LogOut size={17} />
          Sign out
        </button>
      </div>
    </section>
  );
}
