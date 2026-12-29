import os
import io
from pathlib import Path
from typing import Optional, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from pypdf import PdfReader

from google import genai
from google.genai import types


# =====================================================
# CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()

MAX_DOCUMENT_LENGTH = 14000
MAX_HISTORY_MESSAGES = 20          # nb de messages conservés (user + assistant)
MAX_HISTORY_CHARS = 12000          # limite globale de l'historique envoyé

api = FastAPI(
    title="EduSmart AI API",
    description="Assistant pédagogique intelligent",
    version="2.1.0",
)

api.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =====================================================
# MODÈLES
# =====================================================

class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    document_text: Optional[str] = ""
    messages: Optional[List[ChatMessage]] = []


class AskResponse(BaseModel):
    question: str
    answer: str
    model: str
    provider: str


# =====================================================
# EXTRACTION PDF
# =====================================================

def extract_pdf_bytes(content: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(content))

        if reader.is_encrypted:
            raise ValueError("Ce PDF est protégé par un mot de passe.")

        pages = []
        for number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(f"\n--- PAGE {number} ---\n{page_text}")

        result = "\n".join(pages).strip()

        if not result:
            raise ValueError(
                "Aucun texte trouvé. Ce PDF est peut-être un document scanné."
            )

        return result

    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Impossible de lire le PDF : {exc}")


# =====================================================
# PROMPT SYSTÈME
# =====================================================

SYSTEM_PROMPT = """
Tu es EduSmart AI, un assistant pédagogique intelligent.

Ton rôle est d'aider les étudiants à comprendre leurs cours.

Règles :
1. Réponds principalement en français.
2. Explique les notions avec des mots simples.
3. Organise les réponses avec des titres et des listes.
4. Donne des exemples pratiques lorsque c'est utile.
5. Pour les exercices, explique les étapes de résolution.
6. Si un document PDF est fourni, utilise son contenu comme référence.
7. N'invente pas d'informations absentes du document.
8. Si une information n'est pas disponible, indique-le clairement.
9. Adapte la difficulté au niveau de l'étudiant.
10. Encourage la compréhension plutôt que la mémorisation.
11. Tiens compte de l'historique de la conversation : les questions
    précédentes et tes réponses précédentes font partie du contexte.
12. Si l'étudiant fait référence à un élément discuté plus tôt
    ("ce point", "comme tu disais", "approfondis"), appuie-toi sur
    l'historique pour répondre.
"""


# =====================================================
# GÉNÉRATION DE RÉPONSE
# =====================================================

def _build_history_contents(messages: List[ChatMessage]) -> list:
    """Convertit l'historique en objets `types.Content` pour Gemini,
    en respectant les limites de taille."""
    if not messages:
        return []

    trimmed = messages[-MAX_HISTORY_MESSAGES:]

    # On garde les derniers messages en respectant la limite en caractères
    # (parcours du plus récent au plus ancien)
    selected = []
    total = 0
    for msg in reversed(trimmed):
        size = len(msg.content)
        if total + size > MAX_HISTORY_CHARS and selected:
            break
        selected.append(msg)
        total += size
    selected.reverse()

    contents = []
    for msg in selected:
        role = "user" if msg.role == "user" else "model"
        contents.append(
            types.Content(
                role=role,
                parts=[types.Part(text=msg.content)],
            )
        )
    return contents


def generate_answer(
    question: str,
    document_text: str = "",
    messages: Optional[List[ChatMessage]] = None,
) -> str:
    question = (question or "").strip()

    if not question:
        return "Veuillez saisir une question."

    if not GEMINI_API_KEY:
        return "Erreur : GEMINI_API_KEY n'est pas configurée."

    context = (document_text or "").strip()

    if len(context) > MAX_DOCUMENT_LENGTH:
        context = (
            context[:MAX_DOCUMENT_LENGTH]
            + "\n\n[Document tronqué pour respecter la limite de contexte.]"
        )

    # Construit le prompt utilisateur courant
    if context:
        user_prompt = f"""
Voici le contenu du document de cours :

{context}

Question de l'étudiant :
{question}

Réponds en utilisant prioritairement le document fourni.
"""
    else:
        user_prompt = question

    # Historique multi-tours + message courant
    contents = _build_history_contents(messages or [])
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part(text=user_prompt)],
        )
    )

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.3,
                max_output_tokens=1200,
            ),
        )

        answer = response.text
        if not answer:
            return "Gemini n'a pas retourné de réponse."

        return answer.strip()

    except Exception as exc:
        error = str(exc)
        print("ERREUR GEMINI :", error)

        if "API_KEY_INVALID" in error or "401" in error:
            return "Clé API invalide. Vérifiez votre clé dans .env."
        if "403" in error or "PERMISSION_DENIED" in error:
            return "Accès refusé par Gemini."
        if "429" in error or "RESOURCE_EXHAUSTED" in error:
            return "Limite de requêtes atteinte. Réessayez plus tard."
        if "404" in error or "NOT_FOUND" in error:
            return "Modèle Gemini introuvable ou indisponible."

        return "Erreur de communication avec Gemini."


# =====================================================
# ROUTES API
# =====================================================

@api.get("/api/health")
def health():
    return {
        "status": "ok",
        "service": "EduSmart AI",
        "version": "2.1.0",
        "model": GEMINI_MODEL,
        "provider": "Google Gemini",
        "api_key_configured": bool(GEMINI_API_KEY),
    }


@api.post("/api/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="La question ne peut pas être vide.",
        )

    answer = generate_answer(
        question,
        request.document_text or "",
        request.messages or [],
    )

    return AskResponse(
        question=question,
        answer=answer,
        model=GEMINI_MODEL,
        provider="Google Gemini",
    )


@api.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Veuillez sélectionner un fichier PDF.",
        )

    content = await file.read()

    try:
        text = extract_pdf_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    return {
        "filename": file.filename,
        "text": text,
        "length": len(text),
    }


# =====================================================
# FRONTEND REACT (via CDN, sans build)
# Conversation multi-tours + thème clair/sombre
# =====================================================

HTML_PAGE = """
<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>EduSmart AI</title>
  <script crossorigin src="https://unpkg.com/react@18/umd/react.production.min.js"></script>
  <script crossorigin src="https://unpkg.com/react-dom@18/umd/react-dom.production.min.js"></script>
  <script src="https://unpkg.com/@babel/standalone/babel.min.js"></script>
  <script src="https://cdn.jsdelivr.net/npm/marked/marked.min.js"></script>
  <style>
    :root {
      --bg: #f4f5f7;
      --surface: #ffffff;
      --surface-alt: #f9fafb;
      --border: #e3e6ea;
      --border-strong: #cfd4da;
      --text: #1a1d21;
      --text-muted: #5c6370;
      --accent: #2f5fd0;
      --accent-hover: #2449a8;
      --accent-soft: #eaf0fb;
      --success: #1f7a4d;
      --success-soft: #e8f5ee;
      --danger: #b83232;
      --danger-soft: #fbeaea;
      --shadow: 0 1px 2px rgba(16, 24, 40, 0.06), 0 4px 12px rgba(16, 24, 40, 0.04);
      --code-bg: #f3f4f6;
      --pre-bg: #1f2430;
      --pre-text: #e5e7eb;
      --user-bubble: #eaf0fb;
      --assistant-bubble: #f9fafb;
      --radius: 10px;
      --font: 'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif;
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0f1115;
        --surface: #171a21;
        --surface-alt: #1d212a;
        --border: #2a2f3a;
        --border-strong: #3a4150;
        --text: #e6e8ec;
        --text-muted: #9aa2b1;
        --accent: #6b9bff;
        --accent-hover: #8ab0ff;
        --accent-soft: #1e2a44;
        --success: #4ade80;
        --success-soft: #16301f;
        --danger: #f87171;
        --danger-soft: #3a1d1d;
        --shadow: 0 1px 2px rgba(0, 0, 0, 0.4), 0 4px 16px rgba(0, 0, 0, 0.3);
        --code-bg: #232833;
        --pre-bg: #0b0d11;
        --pre-text: #d1d5db;
        --user-bubble: #1e2a44;
        --assistant-bubble: #1d212a;
      }
    }

    * { box-sizing: border-box; }

    html, body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font);
      font-size: 15px;
      line-height: 1.5;
      -webkit-font-smoothing: antialiased;
    }

    .app {
      max-width: 1180px;
      margin: 0 auto;
      padding: 28px 24px 40px;
    }

    header {
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 16px;
      padding-bottom: 18px;
      margin-bottom: 24px;
      border-bottom: 1px solid var(--border);
    }

    header h1 {
      margin: 0;
      font-size: 1.35rem;
      font-weight: 600;
      letter-spacing: -0.01em;
    }

    header .subtitle {
      color: var(--text-muted);
      font-size: 0.85rem;
      margin: 0;
    }

    .reset-btn {
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text-muted);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 0.8rem;
      font-weight: 500;
      cursor: pointer;
      transition: border-color 0.15s, color 0.15s;
      font-family: inherit;
    }
    .reset-btn:hover { border-color: var(--accent); color: var(--accent); }

    .layout {
      display: grid;
      grid-template-columns: 1fr 1.15fr;
      gap: 20px;
      align-items: start;
    }

    @media (max-width: 900px) {
      .layout { grid-template-columns: 1fr; }
    }

    .panel {
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 20px;
      box-shadow: var(--shadow);
    }

    .panel-title {
      font-size: 0.78rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin: 0 0 14px 0;
    }

    .file-zone {
      border: 1px dashed var(--border-strong);
      border-radius: var(--radius);
      padding: 18px;
      text-align: center;
      background: var(--surface-alt);
      transition: border-color 0.15s, background 0.15s;
      cursor: pointer;
      display: block;
      margin-bottom: 14px;
    }
    .file-zone:hover { border-color: var(--accent); background: var(--accent-soft); }
    .file-zone input { display: none; }
    .file-zone .label-main { font-weight: 500; font-size: 0.92rem; }
    .file-zone .label-sub {
      display: block;
      color: var(--text-muted);
      font-size: 0.8rem;
      margin-top: 4px;
    }

    .pdf-badge {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      background: var(--success-soft);
      color: var(--success);
      border: 1px solid var(--success);
      padding: 8px 12px;
      border-radius: 8px;
      font-size: 0.85rem;
      margin-bottom: 14px;
    }
    .pdf-badge .name {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      font-weight: 500;
    }
    .pdf-badge button {
      border: none;
      background: transparent;
      color: var(--success);
      cursor: pointer;
      font-size: 0.8rem;
      font-weight: 600;
      padding: 2px 6px;
      border-radius: 4px;
    }
    .pdf-badge button:hover { background: rgba(0, 0, 0, 0.06); }

    .field-label {
      display: block;
      font-size: 0.82rem;
      font-weight: 600;
      margin: 14px 0 6px;
    }

    textarea {
      width: 100%;
      padding: 10px 12px;
      border-radius: 8px;
      border: 1px solid var(--border-strong);
      background: var(--surface);
      color: var(--text);
      font-family: inherit;
      font-size: 0.95rem;
      resize: vertical;
      min-height: 90px;
      transition: border-color 0.15s, box-shadow 0.15s;
    }
    textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px var(--accent-soft);
    }

    button.primary {
      width: 100%;
      margin-top: 14px;
      padding: 11px 16px;
      border: none;
      border-radius: 8px;
      background: var(--accent);
      color: #ffffff;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s;
      font-family: inherit;
    }
    button.primary:hover:not(:disabled) { background: var(--accent-hover); }
    button.primary:disabled { opacity: 0.55; cursor: not-allowed; }

    .chat-panel {
      display: flex;
      flex-direction: column;
      min-height: 460px;
      max-height: 75vh;
    }

    .messages {
      flex: 1;
      overflow-y: auto;
      padding-right: 4px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }

    .msg {
      padding: 12px 14px;
      border-radius: 10px;
      font-size: 0.93rem;
      line-height: 1.6;
      overflow-wrap: break-word;
    }
    .msg.user {
      background: var(--user-bubble);
      border: 1px solid var(--border);
      align-self: flex-end;
      max-width: 88%;
    }
    .msg.assistant {
      background: var(--assistant-bubble);
      border: 1px solid var(--border);
      align-self: flex-start;
      max-width: 96%;
    }
    .msg-role {
      font-size: 0.72rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--text-muted);
      margin-bottom: 4px;
    }

    .placeholder {
      color: var(--text-muted);
      font-style: italic;
      font-size: 0.9rem;
      margin: auto 0;
      text-align: center;
    }

    .markdown { color: var(--text); font-size: 0.93rem; line-height: 1.65; }
    .markdown h1, .markdown h2, .markdown h3, .markdown h4 {
      margin-top: 1.1em;
      margin-bottom: 0.45em;
      font-weight: 600;
      line-height: 1.3;
    }
    .markdown h1 { font-size: 1.2rem; }
    .markdown h2 { font-size: 1.08rem; }
    .markdown h3 { font-size: 0.98rem; }
    .markdown p { margin: 0.55em 0; }
    .markdown ul, .markdown ol { padding-left: 1.4em; margin: 0.55em 0; }
    .markdown li { margin: 0.22em 0; }
    .markdown code {
      background: var(--code-bg);
      padding: 2px 5px;
      border-radius: 4px;
      font-size: 0.86em;
      font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
    }
    .markdown pre {
      background: var(--pre-bg);
      color: var(--pre-text);
      padding: 14px;
      border-radius: 8px;
      overflow-x: auto;
      margin: 0.8em 0;
    }
    .markdown pre code { background: transparent; color: inherit; padding: 0; }
    .markdown blockquote {
      border-left: 3px solid var(--accent);
      padding-left: 12px;
      margin: 0.8em 0;
      color: var(--text-muted);
    }
    .markdown table { border-collapse: collapse; margin: 0.8em 0; width: 100%; }
    .markdown th, .markdown td {
      border: 1px solid var(--border);
      padding: 6px 10px;
      text-align: left;
    }
    .markdown th { background: var(--surface-alt); font-weight: 600; }

    .error {
      color: var(--danger);
      background: var(--danger-soft);
      border: 1px solid var(--danger);
      border-radius: 8px;
      padding: 10px 14px;
      font-size: 0.9rem;
      margin-top: 14px;
    }

    .typing {
      color: var(--text-muted);
      font-style: italic;
      font-size: 0.88rem;
      padding: 8px 0;
    }

    footer {
      margin-top: 28px;
      padding-top: 16px;
      border-top: 1px solid var(--border);
      color: var(--text-muted);
      font-size: 0.8rem;
      text-align: center;
    }
    footer a { color: var(--accent); text-decoration: none; }
    footer a:hover { text-decoration: underline; }
  </style>
</head>
<body>
  <div id="root"></div>

  <script type="text/babel">
    const { useState, useRef, useEffect } = React;

    function App() {
      const [question, setQuestion] = useState('');
      const [documentText, setDocumentText] = useState('');
      const [pdfName, setPdfName] = useState('');
      const [messages, setMessages] = useState([]); // {role, content}
      const [error, setError] = useState('');
      const [loading, setLoading] = useState(false);
      const [uploading, setUploading] = useState(false);
      const messagesEndRef = useRef(null);

      useEffect(() => {
        if (messagesEndRef.current) {
          messagesEndRef.current.scrollIntoView({ behavior: 'smooth' });
        }
      }, [messages, loading]);

      const handleFileChange = async (e) => {
        const file = e.target.files?.[0];
        if (!file) return;

        if (!file.name.toLowerCase().endsWith('.pdf')) {
          setError('Veuillez sélectionner un fichier PDF.');
          return;
        }

        setError('');
        setUploading(true);
        try {
          const formData = new FormData();
          formData.append('file', file);

          const res = await fetch('/api/upload', {
            method: 'POST',
            body: formData,
          });

          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || "Erreur lors de l'import du PDF.");

          setDocumentText(data.text);
          setPdfName(data.filename);
        } catch (err) {
          setError(err.message);
          setDocumentText('');
          setPdfName('');
        } finally {
          setUploading(false);
        }
      };

      const handleSubmit = async (e) => {
        e.preventDefault();
        const q = question.trim();
        if (!q) {
          setError('Veuillez saisir une question.');
          return;
        }

        setError('');
        setLoading(true);

        // Ajoute le message utilisateur immédiatement
        const newUserMsg = { role: 'user', content: q };
        const historyForApi = [...messages, newUserMsg];
        setMessages(historyForApi);
        setQuestion('');

        try {
          const res = await fetch('/api/ask', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              question: q,
              document_text: documentText,
              messages: historyForApi.slice(0, -1), // historique avant le msg courant
            }),
          });

          const data = await res.json();
          if (!res.ok) throw new Error(data.detail || 'Erreur serveur.');

          setMessages((prev) => [
            ...prev,
            { role: 'assistant', content: data.answer },
          ]);
        } catch (err) {
          setError(err.message);
        } finally {
          setLoading(false);
        }
      };

      const clearPdf = () => {
        setDocumentText('');
        setPdfName('');
        setError('');
      };

      const resetConversation = () => {
        setMessages([]);
        setError('');
        setQuestion('');
      };

      const renderContent = (content) => {
        if (!window.marked) return content;
        return window.marked.parse(content);
      };

      return (
        <div className="app">
          <header>
            <div>
              <h1>EduSmart AI</h1>
              <p className="subtitle">Assistant pédagogique intelligent</p>
            </div>
            {messages.length > 0 && (
              <button className="reset-btn" onClick={resetConversation}>
                Nouvelle conversation
              </button>
            )}
          </header>

          <main className="layout">
            <section className="panel">
              <p className="panel-title">Document de cours</p>

              <label className="file-zone">
                <input
                  type="file"
                  accept=".pdf"
                  onChange={handleFileChange}
                  disabled={uploading}
                />
                <span className="label-main">
                  {uploading ? 'Extraction du texte en cours...' : 'Importer un fichier PDF'}
                </span>
                <span className="label-sub">
                  Cliquez pour sélectionner un document
                </span>
              </label>

              {pdfName && (
                <div className="pdf-badge">
                  <span className="name">{pdfName}</span>
                  <button onClick={clearPdf} title="Retirer le document">
                    Retirer
                  </button>
                </div>
              )}

              <form onSubmit={handleSubmit}>
                <label className="field-label" htmlFor="question">
                  Votre question
                </label>
                <textarea
                  id="question"
                  value={question}
                  onChange={(e) => setQuestion(e.target.value)}
                  placeholder="Exemple : Explique-moi les bases de Python..."
                  rows={5}
                  disabled={loading}
                />
                <button
                  type="submit"
                  className="primary"
                  disabled={loading || uploading}
                >
                  {loading ? 'Génération de la réponse...' : 'Envoyer'}
                </button>
              </form>

              {error && <div className="error">{error}</div>}
            </section>

            <section className="panel chat-panel">
              <p className="panel-title">Conversation</p>
              <div className="messages">
                {messages.length === 0 && !loading && (
                  <p className="placeholder">
                    La conversation apparaîtra ici. Posez votre première question.
                  </p>
                )}
                {messages.map((m, i) => (
                  <div key={i} className={`msg ${m.role}`}>
                    <div className="msg-role">
                      {m.role === 'user' ? 'Vous' : 'EduSmart AI'}
                    </div>
                    {m.role === 'assistant' ? (
                      <div
                        className="markdown"
                        dangerouslySetInnerHTML={{ __html: renderContent(m.content) }}
                      />
                    ) : (
                      <div>{m.content}</div>
                    )}
                  </div>
                ))}
                {loading && (
                  <div className="typing">EduSmart AI réfléchit...</div>
                )}
                <div ref={messagesEndRef} />
              </div>
            </section>
          </main>

          <footer>
            API :
            <a href="/api/health"> /api/health</a> ·
            <a href="/api/ask"> /api/ask</a> ·
            <a href="/api/upload"> /api/upload</a> ·
            <a href="/docs"> /docs</a>
          </footer>
        </div>
      );
    }

    ReactDOM.createRoot(document.getElementById('root')).render(<App />);
  </script>
</body>
</html>
"""


@api.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE


# =====================================================
# LANCEMENT
# =====================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:api", host="0.0.0.0", port=8000, reload=True)