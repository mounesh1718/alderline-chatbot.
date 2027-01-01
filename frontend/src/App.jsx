import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import "./App.css";

const HISTORY_LIMIT = 10;
const TIMEOUT_MS = 150_000;
let sessionId = null; // The backend issues and binds this to an HttpOnly session cookie.
export function Sources({ sources }) {
  if (!sources?.length) return null;
  return <details className="sources"><summary>Sources <span>{sources.length}</span></summary>{sources.map((source) => <div className="source-item" key={source.id}><span className="source-id">[{source.id}]</span>{source.kind === "web" && /^https?:\/\//i.test(source.url || "") ? <a href={source.url} target="_blank" rel="noopener noreferrer">{source.title || "Web source"}</a> : <span>{source.section}<small>{source.source_file} · {source.page_start === source.page_end ? `Page ${source.page_start}` : `Pages ${source.page_start}–${source.page_end}`}</small></span>}</div>)}</details>;
}

export function Answer({ text }) {
  return <div className="answer"><ReactMarkdown>{text}</ReactMarkdown></div>;
}

export default function App() {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");
  const [isListening, setIsListening] = useState(false);
  const [theme, setTheme] = useState(() => {
    try { return localStorage.getItem("chat-theme") === "dark" ? "dark" : "light"; }
    catch { return "light"; }
  });
  const bottomRef = useRef(null);
  const inputRef = useRef(null);
  const recognitionRef = useRef(null);
  const submitPendingRef = useRef(false);

  async function uploadPdf(event, slot) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || uploading) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) { setError("Please choose a PDF file."); return; }
    setUploading(true); setError(""); setUploadMessage(`Processing ${slot} PDF…`);
    try {
      const response = await fetch(`/api/documents/${slot}`, { method: "POST", headers: { "Content-Type": "application/pdf" }, body: file });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "The upload failed. Please try again.");
      setUploadMessage(`${slot === "policy" ? "Policy" : "Product"} document updated.${result.review_required ? " Some pages need review." : ""}${result.cleanup === "pending" ? " Old data cleanup needs attention." : ""}`);
    } catch (err) { setError(err.message || "The upload failed. Please try again."); setUploadMessage(""); }
    finally { setUploading(false); }
  }

  useEffect(() => { bottomRef.current?.scrollIntoView({ behavior: "smooth", block: "end" }); }, [messages, isLoading]);
  useEffect(() => { try { localStorage.setItem("chat-theme", theme); } catch { /* Theme still works for this session. */ } }, [theme]);

  useEffect(() => () => {
    const recognition = recognitionRef.current;
    if (recognition) {
      recognition.onresult = null;
      recognition.onerror = null;
      recognition.onend = null;
      recognition.abort();
    }
  }, []);

  function toggleListening() {
    if (recognitionRef.current) {
      recognitionRef.current.stop();
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setError("Voice input is not supported in this browser. Try Google Chrome or Microsoft Edge.");
      return;
    }

    const recognition = new SpeechRecognition();
    recognition.continuous = true;
    recognition.interimResults = false;
    recognition.lang = document.documentElement.lang || navigator.language || "en-US";
    recognition.onresult = (event) => {
      let transcript = "";
      for (let index = event.resultIndex; index < event.results.length; index += 1) {
        if (event.results[index].isFinal) transcript += event.results[index][0].transcript;
      }
      if (transcript.trim()) {
        setInput((previous) => `${previous}${previous && !/\s$/.test(previous) ? " " : ""}${transcript.trim()}`);
      }
    };
    recognition.onerror = (event) => {
      const messages = {
        "not-allowed": "Microphone access was denied. Allow microphone access in your browser and try again.",
        "service-not-allowed": "Speech recognition is not allowed in this browser. Check your browser settings.",
        "audio-capture": "No microphone was found. Check your microphone and try again.",
        "no-speech": "No speech was detected. Please try again.",
        network: "Speech recognition could not connect. Check your internet connection and try again.",
      };
      if (event.error !== "aborted") setError(messages[event.error] || "Voice input could not start. Please try again.");
    };
    recognition.onend = () => {
      if (recognitionRef.current === recognition) {
        recognitionRef.current = null;
        setIsListening(false);
      }
    };
    try {
      recognitionRef.current = recognition;
      recognition.start();
      setError("");
      setIsListening(true);
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
      setError("Voice input could not start. Check your microphone and try again.");
    }
  }

  async function handleSubmit(event) {
    event.preventDefault();
    const text = input.trim();
    if (!text || isLoading || isListening || submitPendingRef.current) return;
    submitPendingRef.current = true;
    const history = messages.slice(-HISTORY_LIMIT);
    setMessages((prev) => [...prev, { role: "user", content: text }]);
    setInput(""); setError(""); setIsLoading(true);
    try {
      const result = await sendToBackend(text, history);
      setMessages((prev) => [...prev, { role: "assistant", content: result.reply, sources: result.sources || [] }]);
    } catch (err) {
      setMessages((prev) => prev.slice(0, -1));
      setInput(text); setError(err.message);
    } finally {
      submitPendingRef.current = false;
      setIsLoading(false);
      inputRef.current?.focus();
    }
  }

  return (
    <div className={`app-shell ${theme}`}>
      <main className="main-panel">
        <header className="topbar">
          <span className="topbar-title">Alderline <span>Assistant</span></span>
          <div className="upload-actions">
            <label className="upload-button">{uploading ? "Processing…" : "Upload policy PDF"}<input type="file" accept=".pdf,application/pdf" disabled={uploading} onChange={(event) => uploadPdf(event, "policy")} /></label>
            <label className="upload-button">Upload product PDF<input type="file" accept=".pdf,application/pdf" disabled={uploading} onChange={(event) => uploadPdf(event, "product")} /></label>
          </div>
          <button className="theme-button" type="button" onClick={() => setTheme(theme === "light" ? "dark" : "light")} aria-label={theme === "light" ? "Switch to dark mode" : "Switch to light mode"} title={theme === "light" ? "Switch to dark mode" : "Switch to light mode"}>
            {theme === "light" ? <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" aria-hidden="true"><path d="M20.6 14.3A8.6 8.6 0 0 1 9.7 3.4a8.7 8.7 0 1 0 10.9 10.9Z" /></svg> : <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4" /><path d="M12 2v2M12 20v2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42M2 12h2m16 0h2M4.93 19.07l1.42-1.42m11.3-11.3 1.42-1.42" /></svg>}
          </button>
        </header>
        <section className={`conversation ${messages.length === 0 ? "conversation-empty" : ""}`} aria-label="Conversation" aria-live="polite">
          {messages.length === 0 && !isLoading ? (
            <div className="welcome"><h1>How can I help?</h1></div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => <div key={index} className={`message-row ${message.role}`}><div className="message-content">{message.role === "assistant" ? <Answer text={message.content} /> : <div className="user-message">{message.content}</div>}<Sources sources={message.sources} /></div></div>)}
              {isLoading && <div className="message-row assistant"><div className="typing" role="status" aria-label="Thinking"><span /><span /><span /></div></div>}
              <div ref={bottomRef} />
            </div>
          )}
        </section>
        <div className="composer-area">
          {uploadMessage && <div className="upload-status" role="status">{uploadMessage}</div>}
          {error && <div className="error" role="alert">{error}</div>}
          <form className="composer" onSubmit={handleSubmit}>
            <textarea ref={inputRef} rows="2" value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); event.currentTarget.form.requestSubmit(); } }} placeholder="Ask anything..." disabled={isLoading} aria-label="Your message" />
            <div className="composer-bottom">
              <span className="listening-status" role="status">{isListening ? "Listening… tap the mic to finish" : ""}</span>
              <div className="composer-actions">
                <button className={`mic-button ${isListening ? "active" : ""}`} type="button" onClick={toggleListening} disabled={isLoading} aria-label={isListening ? "Stop voice input" : "Start voice input"} aria-pressed={isListening} title={isListening ? "Stop voice input" : "Start voice input"}>
                  <svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><rect x="9" y="2" width="6" height="12" rx="3" /><path d="M5 10v1a7 7 0 0 0 14 0v-1M12 18v4M8 22h8" /></svg>
                </button>
                <button className="send-button" type="submit" disabled={isLoading || isListening || !input.trim()} aria-label="Send message"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d="M12 19V5M6 11l6-6 6 6" /></svg></button>
              </div>
            </div>
          </form>
        </div>
      </main>
    </div>
  );
}

async function sendToBackend(message, history) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
  try {
    const response = await fetch("/api/chat", { method: "POST", credentials: "same-origin", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message, ...(sessionId ? { session_id: sessionId } : {}) }), signal: controller.signal });
    const data = await response.json().catch(() => null);
    if (!response.ok) throw new Error(readErrorMessage(data, response.status));
    sessionId = data.session_id;
    return { reply: data.answer, sources: [] };
  } catch (err) {
    if (err.name === "AbortError") throw new Error("The request timed out. Please try again.");
    if (err instanceof TypeError) throw new Error("Could not reach the server. Is the frontend dev server still running?");
    throw err;
  } finally { clearTimeout(timer); }
}

function readErrorMessage(data, status) {
  if (typeof data?.detail === "string") return data.detail;
  if (Array.isArray(data?.detail) && data.detail[0]?.msg) return data.detail[0].msg;
  return `Request failed (status ${status}). Is the backend running on port 8000?`;
}
