import { useEffect, useRef, useState } from "react";
import { UserPlus, UsersRound, Pencil, Trash2, Search } from "lucide-react";
import { ErrorAlert } from "../components/ui";
import {
  grantMembership,
  loadMembers,
  revokeMembership,
  type Workspace,
  type WorkspaceMember,
  type GrantedRole,
} from "../services/accountService";
import { normalizeApiError, type NormalizedApiError } from "../utils/errors";

export function WorkspaceMembers({
  workspace,
  pending,
  setPending,
}: {
  workspace: Workspace;
  pending: boolean;
  setPending: (value: boolean) => void;
}) {
  const [members, setMembers] = useState<WorkspaceMember[] | null>(null);
  const [retry, setRetry] = useState(0);
  const [loadError, setLoadError] = useState<NormalizedApiError | null>(null);
  const [error, setError] = useState<NormalizedApiError | null>(null);
  const [message, setMessage] = useState("");
  const [filter, setFilter] = useState("");
  const [removing, setRemoving] = useState<WorkspaceMember | null>(null);
  const [editing, setEditing] = useState<WorkspaceMember | null>(null);
  const [target, setTarget] = useState("");
  const [role, setRole] = useState<GrantedRole>("analyst");
  const roles = useRef<HTMLSelectElement>(null);
  const owner = workspace.role === "owner";

  useEffect(() => {
    const controller = new AbortController();
    void loadMembers(workspace.id, controller.signal)
      .then((list) => {
        if (!controller.signal.aborted) setMembers(list);
      })
      .catch((cause) => {
        if (!controller.signal.aborted) setLoadError(normalizeApiError(cause));
      });
    return () => controller.abort();
  }, [workspace.id, retry]);

  function edit(member: WorkspaceMember | null) {
    setTarget(member?.account_id ?? "");
    setRole(member && member.role !== "owner" ? member.role : "analyst");
    setEditing(member);
    setRemoving(null);
    setError(null);
    setMessage("");
    if (member) roles.current?.focus();
  }

  async function update(remove: WorkspaceMember | null) {
    if (pending) return;
    setPending(true);
    setError(null);
    setMessage("");
    try {
      if (remove) {
        await revokeMembership(workspace.id, remove.account_id);
        setMembers(
          (list) =>
            list?.filter((m) => m.account_id !== remove.account_id) ?? null,
        );
        setRemoving(null);
        setMessage("Access removed for " + remove.email + ".");
      } else {
        const result = await grantMembership(workspace.id, target.trim(), role);
        setMembers((list) =>
          list
            ? [
                ...list.filter((m) => m.account_id !== result.account_id),
                result,
              ].sort((a, b) => a.email.localeCompare(b.email))
            : null,
        );
        edit(null);
        setFilter("");
        setMessage(
          "Saved " + result.role + " access for " + result.email + ".",
        );
      }
    } catch (cause) {
      setError(normalizeApiError(cause));
    } finally {
      setPending(false);
    }
  }

  const visible = members?.filter((m) =>
    m.email.toLowerCase().includes(filter.trim().toLowerCase()),
  );
  return (
    <section className="ac-card ac-team" aria-labelledby="ac-members-title">
      <header className="ac-card-heading">
        <UsersRound size={21} />
        <h2 id="ac-members-title">Workspace members</h2>
        {members && <span className="ac-count">{members.length}</span>}
      </header>
      {loadError ? (
        <ErrorAlert
          title="Couldn’t load members"
          error={loadError}
          onRetry={() => {
            setLoadError(null);
            setRetry((n) => n + 1);
          }}
        />
      ) : !members ? (
        <p className="ac-note" role="status">
          Loading members…
        </p>
      ) : (
        <>
          {removing ? (
            <div
              role="group"
              aria-label="Confirm removal"
              className="ac-confirm"
            >
              <strong>
                Remove {removing.email} from {workspace.name}?
              </strong>
              <p className="ac-note">
                They will lose access to this workspace and its reports.
              </p>
              <div className="ac-buttons">
                <button
                  type="button"
                  className="ac-danger"
                  disabled={pending}
                  onClick={() => void update(removing)}
                >
                  Confirm removal
                </button>
                <button
                  type="button"
                  className="ac-text"
                  autoFocus
                  disabled={pending}
                  onClick={() => {
                    setRemoving(null);
                    setError(null);
                  }}
                >
                  Cancel
                </button>
              </div>
            </div>
          ) : (
            <form
              className="ac-members-form"
              onSubmit={(e) => {
                e.preventDefault();
                void update(null);
              }}
            >
              {editing && (
                <div className="ac-editing">
                  Editing {editing.email}
                  <button
                    type="button"
                    disabled={pending}
                    className="ac-text"
                    onClick={() => edit(null)}
                  >
                    Cancel
                  </button>
                </div>
              )}
              <label>
                Member account ID
                <input
                  name="account"
                  required
                  value={target}
                  readOnly={!!editing}
                  disabled={pending}
                  placeholder="Paste an account ID"
                  onChange={(e) => setTarget(e.target.value)}
                />
              </label>
              <label>
                Member role
                <select
                  name="role"
                  ref={roles}
                  value={role}
                  disabled={pending}
                  onChange={(e) => setRole(e.target.value as GrantedRole)}
                >
                  <option value="analyst">Analyst</option>
                  <option value="viewer">Viewer</option>
                  {owner && <option value="admin">Admin</option>}
                </select>
              </label>
              <button
                type="submit"
                className="ac-primary"
                disabled={pending || !target.trim()}
              >
                {editing ? <Pencil size={16} /> : <UserPlus size={17} />}Save
                access
              </button>
            </form>
          )}
          {error && <ErrorAlert error={error} title="Couldn’t update access" />}
          {message && (
            <p role="status" className="ac-success">
              {message}
            </p>
          )}
          {(members.length > 5 || filter) && (
            <div className="ac-field">
              <Search size={17} />
              <input
                aria-label="Filter members by email"
                type="search"
                placeholder="Find a member by email"
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
            </div>
          )}
          {visible?.length ? (
            <ul aria-label="Workspace members">
              {visible.map((m) => {
                const editable =
                  m.role !== "owner" && (owner || m.role !== "admin");
                return (
                  <li key={m.account_id}>
                    <span className="ac-avatar" aria-hidden="true">
                      {m.email[0]}
                    </span>
                    <span className="ac-email">{m.email}</span>
                    <span className="ac-role">{m.role}</span>
                    {editable && (
                      <div className="ac-row-actions">
                        <button
                          type="button"
                          aria-label={"Change role for " + m.email}
                          title="Change role"
                          disabled={pending}
                          onClick={() => edit(m)}
                        >
                          <Pencil size={16} />
                        </button>
                        <button
                          type="button"
                          aria-label={"Remove access for " + m.email}
                          title="Remove access"
                          className="ac-remove"
                          disabled={pending}
                          onClick={() => {
                            edit(null);
                            setRemoving(m);
                          }}
                        >
                          <Trash2 size={16} />
                        </button>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="ac-note">
              {members.length
                ? "No matching members."
                : "No members to display."}
            </p>
          )}
        </>
      )}
    </section>
  );
}
