// Talking to the server: authentication, errors and downloads.

const KEY = "hindsight.token";
let asking = null; // one prompt, however many requests were refused

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

export async function signOut(account) {
  if (account) await request("/api/session", { method: "DELETE" });
  sessionStorage.removeItem(KEY);
}
export const hasToken = () => sessionStorage.getItem(KEY) != null;

/** People with a company account need no key. Leaving the page is fine: nothing is shown yet. */
async function offerAccount() {
  const { account } = await fetch("/auth/options").then((r) => r.json()).catch(() => ({}));
  if (!account) return;
  const link = document.querySelector("#login-link");
  link.textContent = `Sign in with your ${account}`;
  link.href = `/auth/login?next=${encodeURIComponent(location.hash.slice(0, 500))}`;
  document.querySelector("#login-account").hidden = false;
  document.querySelector("#login-hint").hidden = true;
  document.querySelector("#login-form button").classList.remove("primary");
}

function promptToken(rejected) {
  const dialog = document.querySelector("#login");
  const input = document.querySelector("#token");
  document.querySelector("#login-error").hidden = !rejected;
  offerAccount();
  return new Promise((done) => {
    dialog.addEventListener("close", () => {
      if (input.value) sessionStorage.setItem(KEY, input.value.trim());
      input.value = "";
      done();
    }, { once: true });
    if (!dialog.open) dialog.showModal();
  });
}

function askToken(used) {
  // A late 401 for an older token needs a retry, not a second prompt.
  if (sessionStorage.getItem(KEY) !== used) return Promise.resolve();
  asking ??= promptToken(used != null).finally(() => { asking = null; });
  return asking;
}

function describe(body, status) {
  const detail = body?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`).join("; ");
  }
  if (status === 403) return "Your role does not allow this.";
  return `The server rejected this request (HTTP ${status}).`;
}

export async function request(path, { method = "GET", json, form, blob = false, headers: heard } = {}) {
  for (;;) {
    const token = sessionStorage.getItem(KEY);
    const headers = {};
    if (token) headers.Authorization = `Bearer ${token}`;
    if (json !== undefined) headers["Content-Type"] = "application/json";
    let response;
    try {
      response = await fetch(path, {
        method, headers, body: json !== undefined ? JSON.stringify(json) : form,
      });
    } catch {
      throw new ApiError("Cannot reach the server. Check that it is still running.", 0);
    }
    if (response.status === 401) {
      await askToken(token);
      continue;
    }
    if (response.ok) {
      if (method !== "GET") dispatchEvent(new Event("hindsight-changed")); // the audit log has grown
      if (response.status === 204) return null;
      heard?.(response.headers);
      return blob ? response.blob() : response.json().catch(() => null);
    }
    const body = await response.json().catch(() => null);
    throw new ApiError(describe(body, response.status), response.status);
  }
}

export const query = (params) => {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== "" && v != null) q.set(k, v);
  const s = q.toString();
  return s ? `?${s}` : "";
};

export const id = (value) => encodeURIComponent(value);

export function saveBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/** Downloads go through fetch because a plain link cannot carry the access token. */
export async function download(path, filename) {
  saveBlob(await request(path, { blob: true }), filename);
}
