// Frontend controller for SSE agent streaming, report rendering, budget chart, PDF export, and saved trips.

(() => {
  "use strict";

  const state = {
    threadId: null,
    currentPlan: null,
    currentMarkdown: "",
    timerInterval: null,
    startedAt: 0,
    allExpanded: true,
  };

  // DOM Shortcuts
  const $ = (id) => document.getElementById(id);

  function escapeHtml(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message) {
    const el = $("toast");
    el.textContent = message;
    el.classList.remove("hidden");
    clearTimeout(showToast._t);
    showToast._t = setTimeout(() => el.classList.add("hidden"), 2800);
  }

  function showError(title, message) {
    $("errorTitle").textContent = title;
    $("errorMessage").textContent = message;
    $("errorBanner").classList.remove("hidden");
    $("errorBanner").scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function hideError() {
    $("errorBanner").classList.add("hidden");
  }

  // Health & saved sessions
  async function checkHealthAndSessions() {
    try {
      const [hRes, sRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/sessions"),
      ]);
      if (hRes.ok) {
        const h = await hRes.json();
        const pill = $("dbStatusPill");
        const txt = $("dbStatusText");
        if (h.database?.connected) {
          pill.classList.add("connected");
          pill.classList.remove("preview");
          txt.textContent = "PostgreSQL Live";
          pill.title = h.database.message;
        } else {
          pill.classList.add("preview");
          pill.classList.remove("connected");
          txt.textContent = "Local Preview";
          pill.title = h.database?.message || "Set DATABASE_URL for Render PostgreSQL";
        }
        $("drawerDbNote").textContent =
          h.database?.message || "Connect Render PostgreSQL via DATABASE_URL for permanent trip history.";
      }
      if (sRes.ok) {
        const s = await sRes.json();
        renderSavedSessions(s.sessions || []);
      }
    } catch {
      $("dbStatusText").textContent = "Offline";
    }
  }

  function renderSavedSessions(sessions) {
    $("savedCountBadge").textContent = sessions.length;
    const list = $("savedTripsList");
    if (!sessions.length) {
      list.innerHTML = `
        <div class="area-card" style="text-align:center; padding:1.6rem;">
          <strong>No saved trips yet</strong>
          <span>Generate your first travel plan and it will be checkpointed here automatically.</span>
        </div>`;
      return;
    }

    list.innerHTML = sessions
      .map(
        (s) => `
      <article class="saved-item" data-thread="${escapeHtml(s.thread_id)}">
        <div class="saved-item-top">
          <h4>${escapeHtml(s.trip_title || `${s.origin} to ${s.destination}`)}</h4>
          <button type="button" class="saved-delete" data-delete="${escapeHtml(s.thread_id)}" title="Delete trip">×</button>
        </div>
        <div class="saved-meta">
          ${escapeHtml(s.origin)} → ${escapeHtml(s.destination)} · ${escapeHtml(s.days)}d · ${escapeHtml(s.travelers)} pax
          ${s.total_display ? `· ${escapeHtml(s.total_display)}` : ""}
        </div>
      </article>`
      )
      .join("");

    list.querySelectorAll(".saved-item").forEach((card) => {
      card.addEventListener("click", async (e) => {
        if (e.target.closest(".saved-delete")) return;
        const tid = card.dataset.thread;
        await loadSavedTrip(tid);
      });
    });

    list.querySelectorAll(".saved-delete").forEach((btn) => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const tid = btn.dataset.delete;
        const res = await fetch(`/api/sessions/${encodeURIComponent(tid)}`, { method: "DELETE" });
        if (res.ok) {
          showToast("Saved trip removed");
          checkHealthAndSessions();
        }
      });
    });
  }

  async function loadSavedTrip(threadId) {
    try {
      const res = await fetch(`/api/sessions/${encodeURIComponent(threadId)}`);
      if (!res.ok) throw new Error("Could not load that saved trip.");
      const data = await res.json();
      state.threadId = data.thread_id;
      state.currentPlan = data.plan;
      state.currentMarkdown = data.markdown || "";
      renderReport(data.plan);
      closeDrawer();
      $("reportShell").classList.remove("hidden");
      $("reportShell").scrollIntoView({ behavior: "smooth" });
      showToast("Loaded from memory");
    } catch (err) {
      showError("Could not load trip", err.message);
    }
  }

  function openDrawer() {
    $("drawerOverlay").classList.remove("hidden");
    $("historyDrawer").classList.remove("hidden");
    checkHealthAndSessions();
  }

  function closeDrawer() {
    $("drawerOverlay").classList.add("hidden");
    $("historyDrawer").classList.add("hidden");
  }

  // Form controls
  function initFormInteractions() {
    // Quick route chips
    document.querySelectorAll(".route-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("originInput").value = btn.dataset.from;
        $("destinationInput").value = btn.dataset.to;
        if (btn.dataset.days) $("daysInput").value = btn.dataset.days;
        $("destinationInput").focus();
      });
    });

    // Swap origin & destination
    $("swapRouteBtn").addEventListener("click", () => {
      const a = $("originInput").value;
      $("originInput").value = $("destinationInput").value;
      $("destinationInput").value = a;
    });

    // Stepper buttons
    document.querySelectorAll(".step-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const input = $(btn.dataset.target);
        const min = Number(input.min || 1);
        const max = Number(input.max || 14);
        const next = Math.max(min, Math.min(max, Number(input.value || 1) + Number(btn.dataset.delta)));
        input.value = next;
      });
    });

    // Interest chips
    document.querySelectorAll("#interestChips .chip").forEach((chip) => {
      chip.addEventListener("click", () => chip.classList.toggle("active"));
    });

    // Follow-up quick suggestion chips
    document.querySelectorAll(".followup-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        $("followupInput").value = chip.textContent.trim();
        $("followupInput").focus();
      });
    });

    // Drawer controls
    $("openHistoryBtn").addEventListener("click", openDrawer);
    $("closeHistoryBtn").addEventListener("click", closeDrawer);
    $("drawerOverlay").addEventListener("click", closeDrawer);
    $("dismissErrorBtn").addEventListener("click", hideError);

    // Report action buttons
    $("copyMdBtn").addEventListener("click", copyMarkdown);
    $("printBtn").addEventListener("click", () => window.print());
    $("downloadPdfBtn").addEventListener("click", downloadPdf);
    $("toggleAllDaysBtn").addEventListener("click", toggleAllDays);

    // Form submit
    $("tripForm").addEventListener("submit", handleGenerateSubmit);
    $("followupForm").addEventListener("submit", handleFollowUpSubmit);
  }

  // Multi-agent progress UI
  const STEP_PERCENT = { 0: 4, 1: 22, 2: 48, 3: 74, 4: 94, 5: 100 };

  function resetProgressUI() {
    $("progressPanel").classList.remove("hidden");
    $("celebrationBanner").classList.add("hidden");
    $("reportShell").classList.add("hidden");
    $("activityFeed").innerHTML = "";
    document.querySelector(".spinner").classList.remove("done");
    $("liveStageKicker").textContent = "LAUNCHING WORKFLOW";
    $("liveStatusMessage").textContent = "Preparing your multi-agent travel crew...";
    setTrackProgress(4);

    ["flight_agent", "hotel_agent", "itinerary_agent", "final_agent"].forEach((id) => {
      const card = $(`agentCard-${id}`);
      card.classList.remove("active", "done");
      card.querySelector(".agent-state-badge").textContent = "Waiting";
      const chip = $(`chip-${id}`);
      chip.classList.add("hidden");
      chip.textContent = "";
    });

    state.startedAt = Date.now();
    clearInterval(state.timerInterval);
    $("elapsedTimer").textContent = "00:00";
    state.timerInterval = setInterval(() => {
      const secs = Math.floor((Date.now() - state.startedAt) / 1000);
      const mm = String(Math.floor(secs / 60)).padStart(2, "0");
      const ss = String(secs % 60).padStart(2, "0");
      $("elapsedTimer").textContent = `${mm}:${ss}`;
    }, 500);
  }

  function setTrackProgress(pct) {
    $("trackFill").style.width = `${pct}%`;
    $("trackPlane").style.left = `${pct}%`;
  }

  function addFeedLine(text) {
    const secs = Math.floor((Date.now() - state.startedAt) / 1000);
    const stamp = `${String(Math.floor(secs / 60)).padStart(2, "0")}:${String(secs % 60).padStart(2, "0")}`;
    const line = document.createElement("div");
    line.className = "feed-line";
    line.innerHTML = `<span class="feed-time">${stamp}</span><span>${escapeHtml(text)}</span>`;
    $("activityFeed").prepend(line);
  }

  function markAgentStart(data) {
    const card = $(`agentCard-${data.agent}`);
    if (card) {
      card.classList.add("active");
      card.classList.remove("done");
      card.querySelector(".agent-state-badge").textContent = "Working...";
    }
    $("liveStageKicker").textContent = `STEP ${data.step} OF 4 · ${data.label.toUpperCase()}`;
    $("liveStatusMessage").textContent = data.message;
    setTrackProgress(STEP_PERCENT[data.step] - 8);
    addFeedLine(`${data.label}: ${data.message}`);
  }

  function markAgentDone(data) {
    const card = $(`agentCard-${data.agent}`);
    if (card) {
      card.classList.remove("active");
      card.classList.add("done");
      card.querySelector(".agent-state-badge").textContent = "Done ✓";
      const chip = $(`chip-${data.agent}`);
      if (data.route_badge) {
        chip.textContent = `${data.route_badge}${data.duration ? ` · ${data.duration}` : ""}`;
        chip.classList.remove("hidden");
      } else if (data.weather_badge) {
        chip.textContent = `☀ ${data.weather_badge}`;
        chip.classList.remove("hidden");
      }
    }
    setTrackProgress(STEP_PERCENT[data.step]);
    addFeedLine(`✓ ${data.label} completed — ${data.message}`);
  }

  function stopProgressTimer() {
    clearInterval(state.timerInterval);
  }

  // Submit & stream SSE
  async function handleGenerateSubmit(e) {
    e.preventDefault();
    hideError();

    const origin = $("originInput").value.trim();
    const destination = $("destinationInput").value.trim();
    if (!origin || !destination) {
      showError("Missing locations", "Please enter both your departure location and your destination.");
      return;
    }

    const interests = Array.from(document.querySelectorAll("#interestChips .chip.active")).map(
      (c) => c.dataset.value
    );
    const budgetStyle =
      document.querySelector('input[name="budget_style"]:checked')?.value || "Mid-Range";

    const payload = {
      origin,
      destination,
      days: Number($("daysInput").value || 7),
      travelers: Number($("travelersInput").value || 2),
      start_date: $("startDateInput").value || "",
      currency: $("currencyInput").value || "USD",
      budget_amount: $("budgetAmountInput").value.trim(),
      budget_style: budgetStyle,
      interests,
      notes: $("notesInput").value.trim(),
    };

    const btn = $("generateBtn");
    btn.disabled = true;
    $("generateBtnText").textContent = "Agents Working...";

    resetProgressUI();
    $("progressPanel").scrollIntoView({ behavior: "smooth", block: "start" });

    try {
      const response = await fetch("/api/plan/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok || !response.body) {
        throw new Error(`Server returned HTTP ${response.status}`);
      }

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const frames = buffer.split("\n\n");
        buffer = frames.pop() || "";

        for (const frame of frames) {
          if (!frame.trim()) continue;
          let eventName = "message";
          let dataRaw = "";
          for (const line of frame.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            if (line.startsWith("data:")) dataRaw += line.slice(5).trim();
          }
          if (!dataRaw) continue;
          let parsed;
          try {
            parsed = JSON.parse(dataRaw);
          } catch {
            continue;
          }

          if (eventName === "init") {
            state.threadId = parsed.thread_id;
            addFeedLine(
              `Started trip thread for ${parsed.origin} → ${parsed.destination} (${parsed.days} days)`
            );
          } else if (eventName === "agent_start") {
            markAgentStart(parsed);
          } else if (eventName === "agent_done") {
            markAgentDone(parsed);
          } else if (eventName === "complete") {
            stopProgressTimer();
            setTrackProgress(100);
            document.querySelector(".spinner").classList.add("done");
            $("liveStageKicker").textContent = "COMPLETE · BON VOYAGE";
            $("liveStatusMessage").textContent = "All 4 agents finished and checkpointed your trip!";
            state.threadId = parsed.thread_id;
            state.currentPlan = parsed.plan;
            state.currentMarkdown = parsed.markdown || "";

            renderReport(parsed.plan);
            $("celebrationBanner").classList.remove("hidden");
            $("reportShell").classList.remove("hidden");
            setTimeout(() => {
              $("reportShell").scrollIntoView({ behavior: "smooth", block: "start" });
            }, 450);
            checkHealthAndSessions();
          } else if (eventName === "error") {
            throw new Error(parsed.message || "Workflow failed.");
          }
        }
      }
    } catch (err) {
      stopProgressTimer();
      showError(
        "Could not generate travel plan",
        `${err.message} — Make sure GROQ_API_KEY and TAVILY_API_KEY are set in your .env file.`
      );
    } finally {
      btn.disabled = false;
      $("generateBtnText").textContent = "Generate My Travel Plan";
    }
  }

  // Follow-up refinement
  async function handleFollowUpSubmit(e) {
    e.preventDefault();
    const message = $("followupInput").value.trim();
    if (!message || !state.threadId) return;

    const btn = $("followupBtn");
    btn.disabled = true;
    $("followupBtnText").textContent = "Updating...";

    try {
      const res = await fetch("/api/followup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: state.threadId, message }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      state.currentPlan = data.plan;
      state.currentMarkdown = data.markdown || "";
      renderReport(data.plan);
      $("followupInput").value = "";
      showToast("Trip updated & saved to memory!");
      checkHealthAndSessions();
    } catch (err) {
      showError("Refinement failed", err.message);
    } finally {
      btn.disabled = false;
      $("followupBtnText").textContent = "Update Plan";
    }
  }

  // Report rendering
  function renderReport(plan) {
    const meta = plan.meta || {};
    const fd = meta.flight_data || {};
    const dep = fd.origin_airport || {};
    const arr = fd.destination_airport || {};
    const weather = meta.weather_data || {};
    const budget = plan.budget_breakdown || {};
    const fi = plan.flight_info || {};
    const recs = plan.recommendations || {};

    const routeCode = `${dep.iata || meta.origin || "DEP"} → ${arr.iata || meta.destination || "ARR"}`;
    $("reportRouteStamp").textContent = routeCode;
    $("reportTitle").textContent = plan.trip_title || `${meta.days || 7} Days in ${meta.destination || ""}`;
    $("reportTagline").textContent =
      plan.tagline || `A tailored ${meta.budget_style || ""} itinerary from ${meta.origin || ""} to ${meta.destination || ""}`;

    // Hero stats strip
    $("reportStatsGrid").innerHTML = `
      <div class="hero-stat">
        <span>DURATION</span>
        <strong>${escapeHtml(meta.days || (plan.daily_itinerary || []).length)} Days</strong>
      </div>
      <div class="hero-stat">
        <span>TRAVELERS</span>
        <strong>${escapeHtml(meta.travelers || 1)} ${Number(meta.travelers) === 1 ? "Guest" : "Guests"}</strong>
      </div>
      <div class="hero-stat">
        <span>EST. TOTAL</span>
        <strong>${escapeHtml(budget.total_display || "See Section 5")}</strong>
      </div>
      <div class="hero-stat">
        <span>FLIGHT EST.</span>
        <strong>${escapeHtml(fd.estimated_direct_duration || "See Section 2")}</strong>
      </div>
    `;

    // 1. Summary & Weather
    const paras = String(plan.trip_summary || "")
      .split(/\n+/)
      .filter((p) => p.trim())
      .map((p) => `<p>${escapeHtml(p.trim())}</p>`)
      .join("");
    $("summaryProse").innerHTML = paras || "<p>Your personalized itinerary is ready below.</p>";

    if (weather.available) {
      const daysHtml = (weather.daily || [])
        .map((d) => {
          const shortDate = (d.date || "").slice(5);
          return `<div class="w-day"><span>${escapeHtml(shortDate)}</span><strong>${d.temp_max ?? "—"}°</strong><span>${d.precip_pct ?? 0}% 💧</span></div>`;
        })
        .join("");
      $("weatherCard").innerHTML = `
        <span class="weather-kicker">OPEN-METEO LIVE WEATHER</span>
        <div class="weather-now">
          <span class="weather-temp">${escapeHtml(weather.temp_c)}°C</span>
          <div style="text-align:right;">
            <div class="weather-cond">${escapeHtml(weather.condition)}</div>
            <div class="weather-meta">${escapeHtml(weather.location || meta.destination)}</div>
          </div>
        </div>
        <div class="weather-meta" style="margin-bottom:0.65rem;">
          Humidity ${escapeHtml(weather.humidity)}% · Wind ${escapeHtml(weather.wind_kmh)} km/h
        </div>
        <div class="weather-days">${daysHtml}</div>
      `;
    } else {
      $("weatherCard").innerHTML = `
        <span class="weather-kicker">SEASONAL PACKING NOTE</span>
        <p style="margin:0.5rem 0 0; font-size:0.88rem; color:var(--ink-soft);">
          ${escapeHtml(weather.summary || "Check the local 7-day forecast before packing layers and rain gear.")}
        </p>
      `;
    }

    $("highlightsStrip").innerHTML = (plan.highlights || [])
      .map((h) => `<span class="highlight-pill">✦ ${escapeHtml(h)}</span>`)
      .join("");

    // 2. Flights
    $("routeVisualCard").innerHTML = `
      <div class="route-visual-grid">
        <div>
          <div class="airport-code">${escapeHtml(dep.iata || "DEP")}</div>
          <div class="airport-name">${escapeHtml(dep.name || meta.origin || "")}</div>
        </div>
        <div class="route-arc-mid">
          <svg viewBox="0 0 240 48" fill="none">
            <path d="M12 40 C 70 4, 170 4, 228 40" stroke="#1F6E78" stroke-width="2" stroke-dasharray="5 5"/>
            <circle cx="12" cy="40" r="4.5" fill="#1F6E78"/>
            <circle cx="228" cy="40" r="4.5" fill="#D45D3A"/>
            <path d="M113 13 L129 11 L120 20 L118 15 Z" fill="#D45D3A"/>
          </svg>
          <span class="route-arc-label">
            ${fd.distance_km ? `${Number(fd.distance_km).toLocaleString()} km` : "International route"}
            ${fd.estimated_direct_duration ? ` · ${escapeHtml(fd.estimated_direct_duration)}` : ""}
          </span>
        </div>
        <div>
          <div class="airport-code">${escapeHtml(arr.iata || "ARR")}</div>
          <div class="airport-name">${escapeHtml(arr.name || meta.destination || "")}</div>
        </div>
      </div>
    `;

    const airlines = fi.airlines || [];
    const airlineRows = airlines
      .map(
        (al) => `
      <tr>
        <td><strong>${escapeHtml(al.name)}</strong><br/><small style="color:var(--ink-muted)">${escapeHtml(al.note || "")}</small></td>
        <td>${escapeHtml(al.stops)}</td>
        <td><code>${escapeHtml(al.duration)}</code></td>
        <td><strong>${escapeHtml(al.price_est)}</strong></td>
      </tr>`
      )
      .join("");

    const liveTraffic = (fd.live_origin_traffic || [])
      .map(
        (fl) =>
          `<span class="radar-chip">✈ ${escapeHtml(fl.callsign)}${fl.airline ? ` (${escapeHtml(fl.airline)})` : ""}${
            fl.origin_iata && fl.dest_iata ? ` ${escapeHtml(fl.origin_iata)}→${escapeHtml(fl.dest_iata)}` : ""
          }</span>`
      )
      .join("");

    $("flightContent").innerHTML = `
      <p style="margin:0 0 0.9rem; color:var(--ink-soft);">${escapeHtml(fi.route_overview || "")}</p>
      ${
        airlines.length
          ? `<div class="flight-table-wrap">
              <table class="clean-table">
                <thead>
                  <tr><th>Airline</th><th>Stops / Hub</th><th>Duration</th><th>Est. Round-Trip</th></tr>
                </thead>
                <tbody>${airlineRows}</tbody>
              </table>
            </div>`
          : ""
      }
      <div class="callout callout-teal">
        <span>💡</span>
        <div>
          <strong>Estimated Round-Trip Fare:</strong> ${escapeHtml(fi.estimated_price_range || "Check live aggregators")}
          ${fi.booking_tip ? `<br/><strong>Booking Tip:</strong> ${escapeHtml(fi.booking_tip)}` : ""}
        </div>
      </div>
      <div class="callout callout-amber">
        <span>ℹ️</span>
        <div>${escapeHtml(
          fi.pricing_disclaimer ||
            "Free live flight & ADS-B APIs do not provide real-time ticket pricing. Estimated fares above come from web research and may fluctuate."
        )}</div>
      </div>
      ${
        liveTraffic
          ? `<div class="live-radar-strip">
              <span class="sources-label" style="margin:0;">Live near ${escapeHtml(dep.iata || "origin")} (adsb.lol):</span>
              ${liveTraffic}
            </div>`
          : ""
      }
    `;

    // 3. Hotels
    $("neighborhoodRow").innerHTML = (plan.neighborhoods || [])
      .map(
        (n) => `
      <div class="area-card">
        <strong>📍 ${escapeHtml(n.name)}</strong>
        <span>${escapeHtml(n.vibe)}</span>
        <small>Best for: ${escapeHtml(n.best_for)}</small>
      </div>`
      )
      .join("");

    $("hotelGrid").innerHTML = (plan.hotel_suggestions || [])
      .map((h) => {
        const tierRaw = String(h.tier || "Mid-Range").toLowerCase();
        const tierClass = tierRaw.includes("budget")
          ? "tier-budget"
          : tierRaw.includes("splurge") || tierRaw.includes("lux")
          ? "tier-splurge"
          : "tier-mid";
        const link =
          h.url && /^https?:\/\//i.test(h.url)
            ? `<a href="${escapeHtml(h.url)}" target="_blank" rel="noopener noreferrer" class="hotel-link">View source →</a>`
            : `<span>${escapeHtml(h.best_for || "")}</span>`;
        return `
          <article class="hotel-card">
            <div class="hotel-top">
              <span class="tier-badge ${tierClass}">${escapeHtml(h.tier || "Mid-Range")}</span>
              <span class="hotel-rate">${escapeHtml(h.nightly_rate || "Check rate")}</span>
            </div>
            <h4>${escapeHtml(h.name)}</h4>
            <div class="hotel-area">${escapeHtml(h.neighborhood || "")}</div>
            <p>${escapeHtml(h.why_stay || "")}</p>
            <div class="hotel-foot">
              <span>${escapeHtml(h.best_for || "All travelers")}</span>
              ${link}
            </div>
          </article>
        `;
      })
      .join("");

    // 4. Day-by-Day Itinerary
    state.allExpanded = true;
    $("toggleAllDaysBtn").textContent = "Collapse All";
    $("itineraryTimeline").innerHTML = (plan.daily_itinerary || [])
      .map(
        (d) => `
      <article class="day-card">
        <button type="button" class="day-header" aria-expanded="true">
          <div class="day-head-left">
            <span class="day-badge">DAY ${String(d.day || 0).padStart(2, "0")}</span>
            <div>
              <h4 class="day-title">${escapeHtml(d.title || "Explore")}</h4>
              <span class="day-meta">${escapeHtml(d.theme || "")}${d.neighborhood ? ` · ${escapeHtml(d.neighborhood)}` : ""}</span>
            </div>
          </div>
          <div class="day-head-right">
            ${d.estimated_daily_cost ? `<span class="day-cost-pill">${escapeHtml(d.estimated_daily_cost)}</span>` : ""}
            <svg viewBox="0 0 20 20" fill="none" class="day-chevron">
              <path d="M5 7.5L10 12.5L15 7.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>
        </button>
        <div class="day-body">
          <div class="slots-grid">
            <div class="slot-box">
              <div class="slot-label">🌅 Morning</div>
              <p>${escapeHtml(d.morning || "")}</p>
            </div>
            <div class="slot-box">
              <div class="slot-label">☀️ Afternoon</div>
              <p>${escapeHtml(d.afternoon || "")}</p>
            </div>
            <div class="slot-box">
              <div class="slot-label">🌙 Evening</div>
              <p>${escapeHtml(d.evening || "")}</p>
            </div>
          </div>
          <div class="day-extras">
            ${d.dining ? `<div class="extra-box extra-dining"><strong>🍽 Dining highlight:</strong> ${escapeHtml(d.dining)}</div>` : ""}
            ${d.tip ? `<div class="extra-box extra-tip"><strong>✨ Insider tip:</strong> ${escapeHtml(d.tip)}</div>` : ""}
          </div>
        </div>
      </article>`
      )
      .join("");

    document.querySelectorAll(".day-header").forEach((hdr) => {
      hdr.addEventListener("click", () => {
        const card = hdr.closest(".day-card");
        card.classList.toggle("collapsed");
        hdr.setAttribute("aria-expanded", String(!card.classList.contains("collapsed")));
      });
    });

    // 5. Budget SVG Donut Chart + Breakdown Bars
    renderBudget(budget, meta.currency || "USD");

    // 6. Recommendations
    const tipsHtml = (recs.essential_tips || []).map((t) => `<li>${escapeHtml(t)}</li>`).join("");
    const packHtml = (recs.packing_list || [])
      .map(
        (item, idx) => `
      <label class="pack-item">
        <input type="checkbox" id="pack-${idx}" />
        <span>${escapeHtml(item)}</span>
      </label>`
      )
      .join("");
    const sourcesHtml = (meta.sources || [])
      .filter((s) => s.url && /^https?:\/\//i.test(s.url))
      .map(
        (s) =>
          `<a href="${escapeHtml(s.url)}" target="_blank" rel="noopener noreferrer" class="source-link">${escapeHtml(
            s.title.slice(0, 48)
          )}</a>`
      )
      .join("");

    $("tipsContent").innerHTML = `
      <div class="tips-layout">
        <ul class="tips-list">${tipsHtml}</ul>
        <div class="packing-box">
          <h4>🧳 Packing Checklist</h4>
          <div class="pack-list">${packHtml}</div>
        </div>
      </div>
      <div class="logistics-grid">
        <div class="logistic-card">
          <strong>🚆 Getting Around</strong>
          ${escapeHtml(recs.getting_around || "Check local metro/rail passes on arrival.")}
        </div>
        <div class="logistic-card">
          <strong>💳 Currency &amp; Payments</strong>
          ${escapeHtml(recs.currency_payments || "Keep a mix of local cash and a low-FX card.")}
        </div>
        <div class="logistic-card">
          <strong>🤝 Etiquette &amp; Apps</strong>
          ${escapeHtml(recs.etiquette_safety || "")}
          ${(recs.useful_apps || []).length ? `<br/><small><strong>Apps:</strong> ${escapeHtml(recs.useful_apps.join(", "))}</small>` : ""}
        </div>
      </div>
      ${
        sourcesHtml
          ? `<div class="sources-wrap">
              <span class="sources-label">Verified Web Sources (Tavily)</span>
              <div class="sources-list">${sourcesHtml}</div>
            </div>`
          : ""
      }
    `;
  }

  function renderBudget(budget, currency) {
    const items = budget.items || [];
    const total = items.reduce((sum, i) => sum + Number(i.amount || 0), 0) || Number(budget.total_amount || 0);
    const palette = ["#D45D3A", "#1F6E78", "#D99B26", "#3B7A57", "#5B6B8C", "#9B7B6B"];

    // Build SVG donut arcs
    const r = 78;
    const circumference = 2 * Math.PI * r;
    let offset = 0;
    const arcs = items
      .map((item, idx) => {
        const val = Number(item.amount || 0);
        if (!total || val <= 0) return "";
        const frac = val / total;
        const len = frac * circumference;
        const color = item.color || palette[idx % palette.length];
        const svgArc = `<circle cx="105" cy="105" r="${r}" fill="none" stroke="${escapeHtml(
          color
        )}" stroke-width="26" stroke-dasharray="${len.toFixed(2)} ${circumference.toFixed(
          2
        )}" stroke-dashoffset="${(-offset).toFixed(2)}" transform="rotate(-90 105 105)"/>`;
        offset += len;
        return svgArc;
      })
      .join("");

    const barsHtml = items
      .map((item, idx) => {
        const val = Number(item.amount || 0);
        const pct = total > 0 ? Math.round((val / total) * 100) : 0;
        const color = item.color || palette[idx % palette.length];
        return `
          <div class="budget-row">
            <div class="budget-row-top">
              <span class="budget-cat"><span class="cat-dot" style="background:${escapeHtml(color)}"></span>${escapeHtml(
          item.category
        )}</span>
              <span class="budget-val">${escapeHtml(
                item.total_display || `${val.toLocaleString()} ${currency}`
              )} <small style="color:var(--ink-muted); font-weight:500;">(${pct}%)</small></span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%; background:${escapeHtml(color)};"></div>
            </div>
            <div class="budget-note">${escapeHtml(item.per_person_display ? `${item.per_person_display}/person · ` : "")}${escapeHtml(
          item.notes || ""
        )}</div>
          </div>`;
      })
      .join("");

    const tips = (budget.saving_tips || [])
      .map((t) => `<li>${escapeHtml(t)}</li>`)
      .join("");

    $("budgetGrid").innerHTML = `
      <div class="donut-wrap">
        <svg viewBox="0 0 210 210" class="donut-svg" aria-label="Estimated budget chart">
          <circle cx="105" cy="105" r="${r}" fill="none" stroke="#EFE7DA" stroke-width="26"/>
          ${arcs}
          <text x="105" y="96" text-anchor="middle" class="donut-total-label">EST. TOTAL</text>
          <text x="105" y="120" text-anchor="middle" class="donut-total-value">${escapeHtml(
            budget.total_display || `${total.toLocaleString()} ${currency}`
          )}</text>
        </svg>
        ${
          budget.per_person_display
            ? `<div class="donut-pp">${escapeHtml(budget.per_person_display)} per traveler</div>`
            : ""
        }
      </div>
      <div class="budget-bars">${barsHtml || "<p>No numeric breakdown available.</p>"}</div>
      ${
        tips
          ? `<div class="saving-tips"><h4>💡 Smart Money-Saving Tips</h4><ul>${tips}</ul></div>`
          : ""
      }
    `;
  }

  function toggleAllDays() {
    state.allExpanded = !state.allExpanded;
    document.querySelectorAll(".day-card").forEach((card) => {
      card.classList.toggle("collapsed", !state.allExpanded);
      const hdr = card.querySelector(".day-header");
      if (hdr) hdr.setAttribute("aria-expanded", String(state.allExpanded));
    });
    $("toggleAllDaysBtn").textContent = state.allExpanded ? "Collapse All" : "Expand All";
  }

  // Clipboard & PDF export
  async function copyMarkdown() {
    if (!state.currentMarkdown) return;
    try {
      await navigator.clipboard.writeText(state.currentMarkdown);
      showToast("Markdown report copied!");
    } catch {
      showToast("Could not access clipboard");
    }
  }

  async function downloadPdf() {
    if (!state.currentPlan) return;
    const btn = $("downloadPdfBtn");
    btn.disabled = true;
    $("pdfBtnText").textContent = "Building PDF...";
    try {
      const res = await fetch("/api/export-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ plan: state.currentPlan, markdown: state.currentMarkdown }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const slug = (state.currentPlan.trip_title || "travel-plan")
        .toLowerCase()
        .replace(/[^a-z0-9]+/g, "-")
        .replace(/^-|-$/g, "");
      a.download = `${slug || "travel-plan"}.pdf`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast("PDF downloaded!");
    } catch (err) {
      showError("PDF export failed", `${err.message} — You can also use Print → Save as PDF.`);
    } finally {
      btn.disabled = false;
      $("pdfBtnText").textContent = "Download PDF";
    }
  }

  // Highlight active section pill on scroll
  function initScrollSpy() {
    const sections = document.querySelectorAll(".report-section");
    const pills = document.querySelectorAll(".section-nav .nav-pill");
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            pills.forEach((p) => p.classList.toggle("active", p.getAttribute("href") === `#${id}`));
          }
        });
      },
      { rootMargin: "-30% 0px -60% 0px" }
    );
    sections.forEach((sec) => observer.observe(sec));
  }

  // Boot
  document.addEventListener("DOMContentLoaded", () => {
    initFormInteractions();
    initScrollSpy();
    checkHealthAndSessions();
  });
})();
