import { useState, useRef, useEffect } from "react";

const API_ENDPOINT = "http://localhost:8000/chat";
const CONTACT_EMAIL = "windenergie@provincie-utrecht.nl";

// Tijdelijk uit — zet op true om weer te tonen
const SHOW_PASSAGES = false;
const SHOW_SCORES = false;

const SUGGESTED = [
  "Hoeveel windturbines zijn er gepland?",
  "Hoe kan ik bezwaar maken?",
  "Wat is de afstand tot woningen?",
  "Welke gemeenten hebben plannen?",
];

const NO_ANSWER_PHRASES = [
  "geen goed antwoord geven",
  "niet veilig beantwoorden", 
];

function isNoAnswer(text) {
  const t = text.toLowerCase();
  return NO_ANSWER_PHRASES.some((p) => t.includes(p));
}

async function callRAG(question, history, gebiedsniveau) {
  const body = { question, chat_history: history };
  if (gebiedsniveau) body.gebiedsniveau = gebiedsniveau;
  const res = await fetch(API_ENDPOINT, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const d = await res.json();
  const answer = d.answer ?? "Geen antwoord ontvangen.";
  const noAnswer = d.can_answer === false || isNoAnswer(answer);
  return {
    answer,
    sources: noAnswer ? [] : (d.source_documents ?? []),
    referenceLinks: noAnswer ? [] : (d.reference_links ?? []),
    noAnswer,
    needsGebiedsniveau: d.needs_gebiedsniveau === true,
    gebiedOptions: d.gebied_options ?? [],
    pendingQuestion: d.pending_question ?? "",
  };
}

function buildHistory(messageList) {
  const turns = messageList.filter(m => !m.isWelcome && !m.isGebiedChoice);
  const history = [];
  for (let i = 0; i < turns.length - 1; i += 2) {
    if (turns[i]?.role === "user" && turns[i + 1]?.role === "bot") {
      history.push([turns[i].text, turns[i + 1].text]);
    }
  }
  return history;
}

const uid = () => `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;

function todayLabel() {
  return new Date().toLocaleDateString("nl-NL", {
    day: "numeric",
    month: "long",
    year: "numeric",
  });
}

const WELCOME = {
  role: "bot",
  text: "Hallo, ik ben een AI-chatbot van de provincie Utrecht. "+
  "Ik kan uw vragen over windenergie in de provincie Utrecht beantwoorden.",
  id: uid(),
  isWelcome: true,
};

const C = {
  green:      "#0B6E4F",
  greenLight: "#E8F5F0",
  greenMid:   "#1A9E72",
  greenHover: "#0A5C42",
  white:      "#FFFFFF",
  bg:         "#F7F9F8",
  border:     "#E2EBE7",
  text:       "#1A2E27",
  textSub:    "#5A7268",
  userBg:     "#0B6E4F",
  userText:   "#FFFFFF",
  shadow:     "0 8px 32px rgba(11,110,79,0.18), 0 2px 8px rgba(0,0,0,0.08)",
  shadowBtn:  "0 4px 16px rgba(11,110,79,0.35)",
};

export default function WindChat({ variant = "widget" }) {
  const isEmbedded = variant === "embedded";
  const [open, setOpen]       = useState(false);
  const [msgs, setMsgs]       = useState([WELCOME]);
  const [input, setInput]     = useState("");
  const [loading, setLoading] = useState(false);
  const [feedback, setFb]     = useState({});
  const [activeGebied, setActiveGebied] = useState(null);
  const [pulse, setPulse]     = useState(true);
  const bottomRef  = useRef(null);
  const inputRef   = useRef(null);
  const hasHistory = msgs.some(m => m.role === "user");

  useEffect(() => {
    if (open || isEmbedded) {
      setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
      inputRef.current?.focus();
    }
  }, [open, msgs, loading, isEmbedded]);

  useEffect(() => {
    if (isEmbedded) return;
    const t = setTimeout(() => setPulse(false), 4000);
    return () => clearTimeout(t);
  }, [isEmbedded]);

  async function send(text) {
    const q = (text ?? input).trim();
    if (!q || loading) return;
    setInput("");
    const history = buildHistory(msgs);
    setMsgs(p => [...p, { role: "user", text: q, id: uid() }]);
    setLoading(true);
    try {
      const result = await callRAG(q, history, activeGebied);
      setMsgs(p => [...p, {
        role: "bot",
        text: result.answer,
        sources: result.sources,
        referenceLinks: result.referenceLinks,
        noAnswer: result.noAnswer,
        gebiedOptions: result.needsGebiedsniveau ? result.gebiedOptions : [],
        pendingQuestion: result.pendingQuestion,
        historySnapshot: result.needsGebiedsniveau ? history : null,
        id: uid(),
      }]);
    } catch {
      setMsgs(p => [...p, { role: "bot", text: "Er is een technische fout opgetreden. Probeer het later opnieuw.", error: true, id: uid() }]);
    } finally {
      setLoading(false);
    }
  }

  async function selectGebied(msgId, option, pendingQuestion, historySnapshot) {
    if (loading) return;
    setActiveGebied(option.value);
    setMsgs(p => p.map(m => (m.id === msgId ? { ...m, gebiedResolved: true } : m)));
    setMsgs(p => [...p, { role: "user", text: option.label, isGebiedChoice: true, id: uid() }]);
    setLoading(true);
    try {
      const result = await callRAG(pendingQuestion, historySnapshot ?? [], option.value);
      setMsgs(p => [...p, {
        role: "bot",
        text: result.answer,
        sources: result.sources,
        referenceLinks: result.referenceLinks,
        noAnswer: result.noAnswer,
        id: uid(),
      }]);
    } catch {
      setMsgs(p => [...p, { role: "bot", text: "Er is een technische fout opgetreden. Probeer het later opnieuw.", error: true, id: uid() }]);
    } finally {
      setLoading(false);
    }
  }

  function reset() { setMsgs([WELCOME]); setFb({}); setInput(""); setActiveGebied(null); }

  function contactEmployee(q) {
    const sub = encodeURIComponent("Vraag over windenergie");
    const body = encodeURIComponent(
      `Geachte heer/mevrouw,\n\n`
      + `Ik heb een vraag die via de chatbot niet beantwoord kon worden:\n\n`
      + `“${q}”\n\n`
      + `Kunt u mijn vraag beantwoorden?\n\n`
      + `Met vriendelijke groet,\n\n`,
    );
    window.location.assign(`mailto:${CONTACT_EMAIL}?subject=${sub}&body=${body}`);
  }

  const chatVisible = isEmbedded || open;

  const shellStyle = isEmbedded
    ? {
        width: 380,
        maxWidth: "100%",
        height: 560,
        borderRadius: 20,
        background: C.white,
        boxShadow: C.shadow,
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        fontFamily: "'Inter', system-ui, sans-serif",
        border: `1px solid ${C.border}`,
      }
    : {
        position: "fixed",
        bottom: 94,
        right: 24,
        zIndex: 999,
        width: 370,
        height: 560,
        borderRadius: 20,
        background: C.white,
        boxShadow: C.shadow,
        display: "flex",
        flexDirection: "column",
        overflow: "hidden",
        fontFamily: "'Inter', system-ui, sans-serif",
        animation: "slideUp 0.22s cubic-bezier(0.34,1.56,0.64,1)",
      };

  const chatPanel = chatVisible && (
    <div style={shellStyle}>

          {/* Header */}
          <div style={{
            background: `linear-gradient(135deg, ${C.green}, ${C.greenMid})`,
            padding: "14px 16px", display: "flex", alignItems: "center", gap: 10,
            flexShrink: 0,
          }}>
            <div style={{
              width: 38, height: 38, borderRadius: "50%",
              background: "rgba(255,255,255,0.2)",
              display: "flex", alignItems: "center", justifyContent: "center",
            }}>
              <WindIcon size={20} color="#fff" />
            </div>
            <div style={{ flex: 1 }}>
              <p style={{ margin: 0, fontWeight: 600, fontSize: 13.5, color: "#fff", letterSpacing: 0.1 }}>
                Windenergie Assistent
              </p>
              <p style={{ margin: 0, fontSize: 11, color: "rgba(255,255,255,0.75)" }}>
                Provincie Utrecht
              </p>
              <p style={{ margin: "2px 0 0", fontSize: 10, color: "rgba(255,255,255,0.65)" }}>
                {todayLabel()}
              </p>
            </div>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                <div style={{ width: 6, height: 6, borderRadius: "50%", background: "#7EE8A2" }} />
                <span style={{ fontSize: 10, color: "rgba(255,255,255,0.8)" }}>Online</span>
              </div>
              {hasHistory && (
                <button onClick={reset} title="Gesprek wissen" style={{
                  background: "rgba(255,255,255,0.15)", border: "none",
                  borderRadius: 8, width: 28, height: 28, cursor: "pointer",
                  display: "flex", alignItems: "center", justifyContent: "center",
                  color: "#fff", fontSize: 14,
                }}>↺</button>
              )}
            </div>
          </div>

          {/* Messages */}
          <div style={{
            flex: 1, overflowY: "auto", padding: "14px 12px",
            display: "flex", flexDirection: "column", gap: 10,
            background: C.bg,
          }}>
            {msgs.map((m, i) => (
              <div key={m.id} style={{
                display: "flex", flexDirection: "column",
                alignItems: m.role === "user" ? "flex-end" : "flex-start",
                gap: 4,
              }}>
                {/* Bubble */}
                <div style={{
                  maxWidth: "82%",
                  padding: "9px 13px",
                  borderRadius: m.role === "user"
                    ? "16px 16px 4px 16px"
                    : "4px 16px 16px 16px",
                  background: m.role === "user"
                    ? `linear-gradient(135deg, ${C.greenMid}, ${C.green})`
                    : m.error ? "#FFF0EE"
                    : C.white,
                  color: m.role === "user" ? "#fff"
                    : m.error ? "#C0392B" : C.text,
                  fontSize: 13.5, lineHeight: 1.6,
                  boxShadow: "0 1px 4px rgba(0,0,0,0.07)",
                  border: m.role === "user" ? "none" : `1px solid ${C.border}`,
                  wordBreak: "break-word",
                }}>
                  {m.text}
                </div>

                {m.role === "bot" && m.gebiedOptions?.length > 0 && !m.gebiedResolved && (
                  <div style={{
                    maxWidth: "82%",
                    display: "flex",
                    flexWrap: "wrap",
                    gap: 6,
                  }}>
                    {m.gebiedOptions.map(opt => (
                      <button
                        key={opt.value}
                        type="button"
                        disabled={loading}
                        onClick={() => selectGebied(
                          m.id,
                          opt,
                          m.pendingQuestion,
                          m.historySnapshot,
                        )}
                        style={{
                          fontSize: 12,
                          color: C.green,
                          background: C.greenLight,
                          border: `1px solid ${C.border}`,
                          borderRadius: 20,
                          padding: "6px 12px",
                          cursor: loading ? "default" : "pointer",
                          lineHeight: 1.3,
                          opacity: loading ? 0.6 : 1,
                          transition: "background 0.15s",
                        }}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                )}

                {/* No-answer callout — korte regel + e-mailknop */}
                {m.noAnswer && (
                  <div style={{
                    maxWidth: "82%", background: "#FFFBEA",
                    border: "1px solid #F5C842", borderRadius: 12,
                    padding: "10px 12px", fontSize: 12, color: "#7A5700",
                    display: "flex", flexDirection: "column", gap: 8,
                  }}>
                    <span style={{ lineHeight: 1.45 }}>
                      Een medewerker helpt u graag verder.
                    </span>
                    <a
                      href={`mailto:${CONTACT_EMAIL}?subject=${encodeURIComponent("Vraag over windenergie")}`}
                      onClick={(e) => {
                        e.preventDefault();
                        contactEmployee(msgs[i - 1]?.text ?? "");
                      }}
                      style={{
                        alignSelf: "flex-start",
                        display: "inline-flex", alignItems: "center", gap: 4,
                        background: C.white,
                        border: "1px solid #F5C842", borderRadius: 8,
                        padding: "6px 12px", fontSize: 11.5, color: "#7A5700",
                        cursor: "pointer", textDecoration: "none", fontWeight: 500,
                      }}
                    >
                      ✉ E-mail sturen
                    </a>
                  </div>
                )}

                {/* Passages — tijdelijk uit via SHOW_PASSAGES */}
                {SHOW_PASSAGES && m.role === "bot" && m.sources?.length > 0 && !m.isWelcome && (
                  <PassagesPanel sources={m.sources} />
                )}

                {/* Bronnen — URL's uit kennisbank (niet bij out-of-scope / geen antwoord) */}
                {!m.noAnswer && m.referenceLinks?.length > 0 && (
                  <SourceLinksPanel links={m.referenceLinks} />
                )}

                {/* Feedback — niet bij gebied-keuze, openingsbericht of medewerker-fallback */}
                {m.role === "bot" && !m.error && !m.isWelcome && !m.noAnswer
                  && !(m.gebiedOptions?.length > 0 && !m.gebiedResolved) && hasHistory && (
                  <div style={{ display: "flex", gap: 4, marginLeft: 2 }}>
                    {["👍", "👎"].map((emoji, ti) => {
                      const type = ti === 0 ? "up" : "down";
                      const active = feedback[m.id] === type;
                      return (
                        <button key={type}
                          onClick={() => setFb(p => ({ ...p, [m.id]: p[m.id] === type ? null : type }))}
                          style={{
                            background: active ? (type === "up" ? C.greenLight : "#FFF0EE") : C.white,
                            border: `1px solid ${active ? (type === "up" ? C.green : "#E74C3C") : C.border}`,
                            borderRadius: 8, padding: "2px 8px", fontSize: 11.5,
                            cursor: "pointer", color: active ? (type === "up" ? C.green : "#C0392B") : C.textSub,
                          }}
                        >
                          {emoji} {type === "up" ? "Nuttig" : "Niet nuttig"}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            ))}

            {/* Loading dots */}
            {loading && (
              <div style={{ display: "flex", alignItems: "flex-start" }}>
                <div style={{
                  background: C.white, border: `1px solid ${C.border}`,
                  borderRadius: "4px 16px 16px 16px",
                  padding: "10px 14px", display: "flex", gap: 4,
                }}>
                  {[0, 1, 2].map(n => (
                    <div key={n} style={{
                      width: 6, height: 6, borderRadius: "50%",
                      background: C.green,
                      animation: `bounce 1.2s ease-in-out ${n * 0.2}s infinite`,
                    }} />
                  ))}
                </div>
              </div>
            )}

            <div ref={bottomRef} />
          </div>


          {/* Suggestions */}
          {!hasHistory && !loading && (
            <div style={{
              padding: "8px 12px", display: "flex", flexWrap: "wrap", gap: 6,
              background: C.bg, borderTop: `1px solid ${C.border}`, flexShrink: 0,
            }}>
              {SUGGESTED.map((q, i) => (
                <button key={i} onClick={() => send(q)} style={{
                  fontSize: 11.5, color: C.green,
                  background: C.greenLight,
                  border: `1px solid ${C.border}`,
                  borderRadius: 20, padding: "4px 10px",
                  cursor: "pointer", lineHeight: 1.4,
                  transition: "background 0.15s",
                }}>
                  {q}
                </button>
              ))}
            </div>
          )}

          {/* Input */}
          <div style={{
            padding: "10px 12px", background: C.white,
            borderTop: `1px solid ${C.border}`, flexShrink: 0,
          }}>
            <div style={{
              display: "flex", gap: 8, alignItems: "flex-end",
              background: C.bg, border: `1.5px solid ${C.border}`,
              borderRadius: 14, padding: "7px 8px 7px 13px",
              transition: "border-color 0.15s",
            }}
              onFocus={() => {}}
            >
              <textarea
                ref={inputRef}
                value={input}
                onChange={e => setInput(e.target.value)}
                onKeyDown={e => {
                  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); }
                }}
                placeholder="Stel uw vraag..."
                rows={1}
                style={{
                  flex: 1, resize: "none", border: "none", background: "transparent",
                  fontSize: 13.5, lineHeight: 1.5, outline: "none",
                  color: C.text, fontFamily: "inherit", paddingTop: 2,
                  maxHeight: 90, overflowY: "auto",
                }}
              />
              <button
                onClick={() => send()}
                disabled={!input.trim() || loading}
                style={{
                  width: 32, height: 32, borderRadius: "50%", border: "none",
                  background: input.trim() && !loading
                    ? `linear-gradient(135deg, ${C.greenMid}, ${C.green})`
                    : "#D5E3DE",
                  cursor: input.trim() && !loading ? "pointer" : "default",
                  display: "flex", alignItems: "center", justifyContent: "center",
                  flexShrink: 0, transition: "background 0.15s",
                }}
              >
                <SendIcon color={input.trim() && !loading ? "#fff" : "#A0B8B0"} />
              </button>
            </div>
            <p style={{ margin: "5px 0 0", fontSize: 10, color: C.textSub, textAlign: "center" }}>
              Enter om te sturen · Shift+Enter voor nieuwe regel
            </p>
          </div>
    </div>
  );

  if (isEmbedded) {
    return (
      <>
        {chatPanel}
        <ChatGlobalStyles />
      </>
    );
  }

  return (
    <>
      {/* ── Floating widget-knop ──────────────────────────────────────── */}
      <button
        onClick={() => { setOpen(o => !o); setPulse(false); }}
        aria-label="Windenergie assistent openen"
        style={{
          position: "fixed", bottom: 24, right: 24, zIndex: 1000,
          width: 58, height: 58, borderRadius: "50%", border: "none",
          background: `linear-gradient(135deg, ${C.greenMid}, ${C.green})`,
          boxShadow: C.shadowBtn, cursor: "pointer",
          display: "flex", alignItems: "center", justifyContent: "center",
          transition: "transform 0.2s, box-shadow 0.2s",
        }}
        onMouseEnter={e => e.currentTarget.style.transform = "scale(1.08)"}
        onMouseLeave={e => e.currentTarget.style.transform = "scale(1)"}
      >
        {open ? <XIcon /> : <WindIcon />}
        {pulse && !open && (
          <span style={{
            position: "absolute", top: 0, right: 0,
            width: 14, height: 14, borderRadius: "50%",
            background: "#FF6B35", border: "2px solid #fff",
            animation: "pulseRing 1.5s ease-out infinite",
          }} />
        )}
      </button>

      {chatPanel}

      <ChatGlobalStyles />
    </>
  );
}

function ChatGlobalStyles() {
  return (
    <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');
        @keyframes slideUp {
          from { opacity: 0; transform: translateY(20px) scale(0.96); }
          to   { opacity: 1; transform: translateY(0)    scale(1);    }
        }
        @keyframes bounce {
          0%, 80%, 100% { transform: translateY(0);    opacity: 0.4; }
          40%            { transform: translateY(-5px); opacity: 1;   }
        }
        @keyframes pulseRing {
          0%   { transform: scale(1);   opacity: 1; }
          100% { transform: scale(2.2); opacity: 0; }
        }
      `}</style>
  );
}

function SourceLinksPanel({ links }) {
  const C2 = { green: "#0B6E4F", greenLight: "#E8F5F0", border: "#E2EBE7", textSub: "#5A7268", white: "#FFFFFF" };
  return (
    <div style={{ maxWidth: "82%", display: "flex", flexDirection: "column", gap: 5 }}>
      <span style={{ fontSize: 10.5, color: C2.textSub, marginLeft: 2 }}>Bronnen</span>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
        {links.map((url, i) => {
          const domain = (() => {
            try { return new URL(url).hostname.replace("www.", ""); }
            catch { return `Link ${i + 1}`; }
          })();
          return (
            <a
              key={`${i}-${url}`}
              href={url}
              target="_blank"
              rel="noopener noreferrer"
              style={{
                display: "inline-flex", alignItems: "center", gap: 5,
                background: C2.white, border: `1px solid ${C2.border}`,
                borderRadius: 20, padding: "4px 10px",
                fontSize: 11.5, color: C2.green,
                textDecoration: "none", fontWeight: 500,
                transition: "background 0.15s, border-color 0.15s",
                boxShadow: "0 1px 3px rgba(0,0,0,0.06)",
              }}
              onMouseEnter={e => {
                e.currentTarget.style.background = C2.greenLight;
                e.currentTarget.style.borderColor = C2.green;
              }}
              onMouseLeave={e => {
                e.currentTarget.style.background = C2.white;
                e.currentTarget.style.borderColor = C2.border;
              }}
            >
              <LinkIcon />
              {domain}
            </a>
          );
        })}
      </div>
    </div>
  );
}

function PassagesPanel({ sources }) {
  const [open, setOpen] = useState(false);
  const C2 = { green: "#0B6E4F", sub: "#5A7268", border: "#E2EBE7", textBg: "#FAFCFB" };

  return (
    <div style={{ maxWidth: "82%" }}>
      <button
        onClick={() => setOpen(v => !v)}
        style={{
          background: "none", border: `1px solid ${C2.border}`,
          borderRadius: 20, padding: "3px 10px",
          fontSize: 11.5, color: C2.green, cursor: "pointer",
          display: "inline-flex", alignItems: "center", gap: 4,
          fontWeight: 500,
        }}
      >
        🔍 {open ? "Verberg passages ▲" : `Toon passages (${sources.length}) ▼`}
      </button>

      {open && (
        <div style={{ marginTop: 6, display: "flex", flexDirection: "column", gap: 8 }}>
          {sources.map((src, i) => (
            <div key={i} style={{
              background: C2.textBg, border: `1px solid ${C2.border}`,
              borderRadius: 10, padding: "9px 12px",
              fontSize: 12, lineHeight: 1.6,
            }}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 5, gap: 8 }}>
                <span style={{ fontWeight: 600, color: C2.green, fontSize: 11.5 }}>
                  Fragment {i + 1}{src.metadata?.source ? ` — ${src.metadata.source}` : ""}
                </span>
                <span style={{ color: C2.sub, fontSize: 11, whiteSpace: "nowrap" }}>
                  score: {src.metadata?.score ?? "—"}
                </span>
              </div>
              <p style={{ margin: 0, color: "#1A2E27" }}>{src.page_content || "—"}</p>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

function WindIcon({ size = 22, color = "#fff" }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/>
    </svg>
  );
}

function XIcon() {
  return (
    <svg width={20} height={20} viewBox="0 0 24 24" fill="none" stroke="#fff" strokeWidth="2.5" strokeLinecap="round">
      <line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/>
    </svg>
  );
}

function SendIcon({ color = "#fff" }) {
  return (
    <svg width={15} height={15} viewBox="0 0 24 24" fill="none" stroke={color} strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/>
    </svg>
  );
}

function LinkIcon() {
  return (
    <svg width={11} height={11} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
      <path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/>
      <path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>
    </svg>
  );
}
