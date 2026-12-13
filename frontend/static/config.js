/**
 * Cấu hình kết nối Project 2 (Frontend UI) -> Project 1 (FastAPI REST API Backend).
 *
 * Hỗ trợ:
 * - Tự động nhận diện Backend URL (mặc định http://127.0.0.1:8000 hoặc lấy từ localStorage / query string ?api=...)
 * - Nếu Frontend đang được phục vụ chung origin với Backend (port 8000 / legacy web.app), tự động dùng window.location.origin.
 * - Quản lý danh mục mô hình & đồng bộ trạng thái kết nối cho cả 3 Tab.
 */

(() => {
  const STORAGE_KEY = "drowsiness_api_base_url";

  function normalizeBaseUrl(raw) {
    const trimmed = (raw || "").trim().replace(/\/+$/, "");
    if (!trimmed) return "http://127.0.0.1:8000";
    if (!/^https?:\/\//i.test(trimmed)) {
      return `http://${trimmed}`;
    }
    return trimmed;
  }

  function resolveInitialBaseUrl() {
    const params = new URLSearchParams(window.location.search);
    if (params.get("api")) {
      return normalizeBaseUrl(params.get("api"));
    }
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      return normalizeBaseUrl(saved);
    }
    // Nếu đang mở trực tiếp từ server FastAPI (cùng port 8000)
    if (window.location.port === "8000" && window.location.protocol.startsWith("http")) {
      return window.location.origin;
    }
    return "http://127.0.0.1:8000";
  }

  let baseUrl = resolveInitialBaseUrl();
  let latestCatalog = null;
  let latestHealth = null;
  const listeners = new Set();

  function notify() {
    listeners.forEach((fn) => {
      try {
        fn({ baseUrl, catalog: latestCatalog, health: latestHealth });
      } catch (_) {}
    });
  }

  function getBaseUrl() {
    return baseUrl;
  }

  function setBaseUrl(nextUrl) {
    baseUrl = normalizeBaseUrl(nextUrl);
    localStorage.setItem(STORAGE_KEY, baseUrl);
    notify();
    return baseUrl;
  }

  function getWsUrl(path = "/ws/detect") {
    const u = new URL(baseUrl);
    const proto = u.protocol === "https:" ? "wss:" : "ws:";
    const cleanPath = path.startsWith("/") ? path : `/${path}`;
    return `${proto}//${u.host}${cleanPath}`;
  }

  async function apiFetch(path, options = {}) {
    const cleanPath = path.startsWith("/") ? path : `/${path}`;
    const url = `${baseUrl}${cleanPath}`;
    const resp = await fetch(url, options);
    const contentType = resp.headers.get("content-type") || "";
    const data = contentType.includes("application/json")
      ? await resp.json()
      : { detail: await resp.text() };

    if (!resp.ok) {
      const msg = data?.detail || `HTTP ${resp.status}`;
      throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
    }
    return data;
  }

  async function refreshBackendStatus(reloadModels = false) {
    try {
      const health = await apiFetch("/health");
      const catalog = await apiFetch(
        reloadModels ? "/api/v1/models/reload" : "/api/v1/models",
        { method: reloadModels ? "POST" : "GET" }
      );
      latestHealth = health;
      latestCatalog = catalog;
      notify();
      return { ok: true, health, catalog };
    } catch (err) {
      latestHealth = null;
      latestCatalog = null;
      notify();
      return { ok: false, error: err.message };
    }
  }

  function subscribe(fn) {
    listeners.add(fn);
    return () => listeners.delete(fn);
  }

  window.ApiClient = {
    getBaseUrl,
    setBaseUrl,
    getWsUrl,
    apiFetch,
    refreshBackendStatus,
    subscribe,
    getCatalog: () => latestCatalog,
    getHealth: () => latestHealth,
  };
})();
