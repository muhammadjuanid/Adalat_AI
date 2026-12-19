import { createFileRoute } from "@tanstack/react-router";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import {
  ArrowLeft,
  ArrowRight,
  AudioLines,
  BookOpen,
  CalendarDays,
  Check,
  CheckCircle2,
  CircleAlert,
  CircleHelp,
  Clock3,
  Download,
  ExternalLink,
  FileCheck2,
  FileText,
  FolderOpen,
  Gavel,
  LayoutDashboard,
  ListChecks,
  LockKeyhole,
  Mic,
  NotebookPen,
  Plus,
  Scale,
  Search,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  UserRound,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { canDraft, demoProbability, questions, urduQuestions } from "@/lib/legal-demo";
import {
  getGuidance,
  legalReferences,
  lookupReferences,
  quickScenarios,
  type ReferenceResult,
} from "@/lib/legal-references";
import type { WorkspaceRole } from "@/lib/legal-demo";
import {
  COPYRIGHT_NOTICE,
  GENERAL_DISCLAIMER_EN,
  GENERAL_DISCLAIMER_UR,
} from "@/lib/legal-notices";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Adalat AI — Pakistan Legal Awareness & Reference Assistant" },
      {
        name: "description",
        content:
          "Start with a legal situation, review practical next steps and evidence, and find concise source-linked Pakistani legal references.",
      },
      {
        property: "og:title",
        content: "Adalat AI — Pakistan Legal Awareness & Reference Assistant",
      },
      {
        property: "og:description",
        content:
          "A bilingual legal-awareness workspace with practical checklists, concise references, and advocate-only Word drafts.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

type View = "answer" | "workspace" | "references" | "draft";
type IntakeMode = "case" | "reference";
type Hearing = { id: string; date: string; title: string; synthetic?: boolean };

function Brand({ compact = false }: { compact?: boolean }) {
  return (
    <div className="brand">
      <div className="brand-mark">
        <Scale size={compact ? 20 : 24} strokeWidth={1.7} />
      </div>
      <div>
        <div className="brand-name">
          Adalat AI<span className="text-primary">.</span>
        </div>
        <div className="brand-sub">PAKISTAN LEGAL AWARENESS</div>
      </div>
    </div>
  );
}

function RoleSelector({
  role,
  onChange,
}: {
  role: WorkspaceRole;
  onChange: (role: WorkspaceRole) => void;
}) {
  return (
    <div className="role-selector" aria-label="Select your role">
      <Button
        variant={role === "public" ? "secondary" : "ghost"}
        size="sm"
        onClick={() => onChange("public")}
        aria-pressed={role === "public"}
      >
        <UserRound />
        General Public
      </Button>
      <Button
        variant={role === "advocate" ? "secondary" : "ghost"}
        size="sm"
        onClick={() => onChange("advocate")}
        aria-pressed={role === "advocate"}
      >
        <Scale />
        Advocate / Lawyer
      </Button>
    </div>
  );
}

function LanguageSelector({ urdu, onChange }: { urdu: boolean; onChange: (value: boolean) => void }) {
  return (
    <div className="language-selector" aria-label="Display language">
      <Button
        variant={urdu ? "ghost" : "secondary"}
        size="sm"
        onClick={() => onChange(false)}
        aria-pressed={!urdu}
      >
        EN
      </Button>
      <Button
        variant={urdu ? "secondary" : "ghost"}
        size="sm"
        onClick={() => onChange(true)}
        aria-pressed={urdu}
      >
        اردو
      </Button>
    </div>
  );
}

function LegalDisclaimer({ compact = false }: { compact?: boolean }) {
  return (
    <aside className={`legal-disclaimer ${compact ? "compact" : ""}`} aria-label="Legal disclaimer">
      <div className="disclaimer-icon">
        <ShieldCheck size={18} />
      </div>
      <div>
        <p lang="en">{GENERAL_DISCLAIMER_EN}</p>
        <p lang="ur" dir="rtl" className="urdu-text">
          {GENERAL_DISCLAIMER_UR}
        </p>
      </div>
    </aside>
  );
}

function LegalFooter({ onTerms }: { onTerms: () => void }) {
  return (
    <footer className="legal-footer">
      <p>{COPYRIGHT_NOTICE}</p>
      <Button variant="link" size="sm" onClick={onTerms}>
        Terms of Use &amp; Anti-Scraping Notice
        <ArrowRight />
      </Button>
    </footer>
  );
}

function Modal({
  title,
  children,
  onClose,
  className = "",
}: {
  title: string;
  children: ReactNode;
  onClose: () => void;
  className?: string;
}) {
  const titleId = useId();
  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);
  return (
    <div className="modal-backdrop" onClick={onClose}>
      <section
        className={`modal ${className}`}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-close-row">
          <Button variant="ghost" size="icon" onClick={onClose} aria-label="Close dialog" autoFocus>
            <X />
          </Button>
        </div>
        <h2 id={titleId}>{title}</h2>
        {children}
      </section>
    </div>
  );
}

function Panel({
  title,
  icon: Icon,
  badge,
  children,
}: {
  title: string;
  icon: typeof Scale;
  badge?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section className="panel">
      <div className="panel-head">
        <h3 className="panel-title">
          <Icon />
          {title}
        </h3>
        {badge}
      </div>
      <div className="panel-body">{children}</div>
    </section>
  );
}

function ReferenceLookup({
  role,
  value,
  results,
  urdu,
  onChange,
  onSearch,
}: {
  role: WorkspaceRole;
  value: string;
  results: ReferenceResult[];
  urdu: boolean;
  onChange: (value: string) => void;
  onSearch: () => void;
}) {
  return (
    <div>
      <div className="reference-search-box">
        <label htmlFor="reference-query" className="field-label">
          {role === "advocate" ? "References, sections or citations" : "Reference or section"}
        </label>
        <textarea
          id="reference-query"
          className="case-text reference-query"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          placeholder={
            role === "advocate"
              ? "489-F PPC, 512 CrPC\nOrder XXXVII CPC"
              : "For example: Section 489-F PPC"
          }
          onKeyDown={(event) => {
            if ((event.metaKey || event.ctrlKey) && event.key === "Enter") onSearch();
          }}
        />
        <div className="reference-search-footer">
          <p>
            {role === "advocate"
              ? "Batch lookup: separate references with commas or new lines."
              : "One concise reference at a time. No full books are loaded."}
          </p>
          <Button onClick={onSearch}>
            <Search />
            {role === "advocate" ? "Look up batch" : "Find short summary"}
          </Button>
        </div>
      </div>
      {results.length > 0 && (
        <div className="reference-results" aria-live="polite">
          {results.map((result, index) => (
            <article className="reference-card" key={`${result.query}-${index}`}>
              <div className="reference-card-top">
                <div>
                  <span className="reference-query-label">{result.query}</span>
                  <h3>{result.status === "VERIFIED" ? result.record.citation : "No verified record"}</h3>
                </div>
                <span className={`pill ${result.status === "VERIFIED" ? "pill-green" : "pill-red"}`}>
                  {result.status === "VERIFIED" ? <CheckCircle2 /> : <CircleAlert />}
                  {result.status}
                </span>
              </div>
              {result.status === "VERIFIED" ? (
                <>
                  <h4>{urdu ? result.record.titleUr : result.record.title}</h4>
                  <p className="reference-summary">
                    {urdu ? result.record.summaryUr : result.record.summary}
                  </p>
                  <div className="reference-source">
                    <div>
                      <strong>{result.record.sourceName}</strong>
                      <span>{result.record.sourceEdition} · Check current amendments and local applicability.</span>
                    </div>
                    <a href={result.record.sourceUrl} target="_blank" rel="noreferrer">
                      Open source
                      <ExternalLink />
                    </a>
                  </div>
                </>
              ) : (
                <p className="not-found-inline">
                  No summary, citation or ruling was generated. Try an exact statutory reference or consult a verified source.
                </p>
              )}
            </article>
          ))}
        </div>
      )}
    </div>
  );
}

function Index() {
  const [urdu, setUrdu] = useState(false);
  const [role, setRole] = useState<WorkspaceRole>("public");
  const [submitted, setSubmitted] = useState(false);
  const [view, setView] = useState<View>("answer");
  const [mode, setMode] = useState<IntakeMode>("case");
  const [text, setText] = useState("");
  const [referenceInput, setReferenceInput] = useState("");
  const [referenceResults, setReferenceResults] = useState<ReferenceResult[]>([]);
  const [missingReferences, setMissingReferences] = useState<string[]>([]);
  const [termsOpen, setTermsOpen] = useState(false);
  const [followUpOpen, setFollowUpOpen] = useState(false);
  const [answers, setAnswers] = useState<Record<string, string>>({});
  const [notice, setNotice] = useState("");
  const [recording, setRecording] = useState(false);
  const [audioUrl, setAudioUrl] = useState("");
  const [fileName, setFileName] = useState("");
  const [voiceStatus, setVoiceStatus] = useState(
    "Automatic transcription is not connected. You can record audio, then type or edit the case text yourself.",
  );
  const [evidenceChecked, setEvidenceChecked] = useState<string[]>([]);
  const [notes, setNotes] = useState("");
  const [hearings, setHearings] = useState<Hearing[]>([
    {
      id: "SYN-DIARY-001",
      date: "2026-12-12",
      title: "Sample: document review with advocate",
      synthetic: true,
    },
  ]);
  const [hearingDate, setHearingDate] = useState("");
  const [hearingTitle, setHearingTitle] = useState("");
  const [draftType, setDraftType] = useState("Legal Notice");
  const [showAnalytics, setShowAnalytics] = useState(false);
  const [boosts, setBoosts] = useState<string[]>([]);
  const recorder = useRef<MediaRecorder | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const t = (en: string, ur: string) => (urdu ? ur : en);
  const guidance = getGuidance(text);
  const probability = demoProbability(boosts.length);
  const followUpQuestions = role === "advocate" ? questions.advocate : questions.plaintiff;
  const followUpQuestionsUr = role === "advocate" ? urduQuestions.advocate : urduQuestions.plaintiff;

  useEffect(() => {
    if (!notice) return;
    const timer = setTimeout(() => setNotice(""), 5000);
    return () => clearTimeout(timer);
  }, [notice]);

  useEffect(
    () => () => {
      stream.current?.getTracks().forEach((track) => track.stop());
    },
    [],
  );

  useEffect(
    () => () => {
      if (audioUrl) URL.revokeObjectURL(audioUrl);
    },
    [audioUrl],
  );

  const show = (message: string) => setNotice(message);

  const changeRole = (next: WorkspaceRole) => {
    setRole(next);
    setAnswers({});
    setReferenceResults([]);
    if (next === "public" && view === "draft") setView("answer");
  };

  const performLookup = () => {
    if (!referenceInput.trim()) {
      show(t("Enter a reference or section first.", "پہلے حوالہ یا دفعہ درج کریں۔"));
      return;
    }
    const results = lookupReferences(referenceInput, role);
    setReferenceResults(results);
    const missing = results.filter((result) => result.status === "NOT_FOUND").map((result) => result.query);
    if (missing.length > 0) setMissingReferences(missing);
    setSubmitted(true);
    setView("references");
  };

  const submitCase = () => {
    if (mode === "reference") {
      performLookup();
      return;
    }
    if (!text.trim()) {
      show(t("Describe your situation or choose a quick scenario.", "اپنی صورتحال لکھیں یا فوری منظرنامہ منتخب کریں۔"));
      return;
    }
    setEvidenceChecked([]);
    setShowAnalytics(false);
    setSubmitted(true);
    setView("answer");
  };

  const openScenario = (scenarioText: string) => {
    setMode("case");
    setText(scenarioText);
    setEvidenceChecked([]);
    setShowAnalytics(false);
    setSubmitted(true);
    setView("answer");
  };

  const newCase = () => {
    setSubmitted(false);
    setView("answer");
    setMode("case");
    setText("");
    setReferenceInput("");
    setReferenceResults([]);
    setEvidenceChecked([]);
    setAnswers({});
    setFileName("");
    setAudioUrl("");
    setShowAnalytics(false);
    setBoosts([]);
  };

  const record = async () => {
    if (recording) {
      recorder.current?.stop();
      setRecording(false);
      return;
    }
    try {
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
        setVoiceStatus("Voice transcription is unavailable in this browser. The text box remains editable; please type your situation.");
        return;
      }
      const media = await navigator.mediaDevices.getUserMedia({ audio: true });
      stream.current = media;
      const rec = new MediaRecorder(media);
      recorder.current = rec;
      const chunks: Blob[] = [];
      rec.ondataavailable = (event) => chunks.push(event.data);
      rec.onstop = () => {
        const blob = new Blob(chunks, { type: rec.mimeType });
        setAudioUrl(URL.createObjectURL(blob));
        media.getTracks().forEach((track) => track.stop());
        setVoiceStatus("Recording saved for playback only. Transcription is unavailable; type or edit the case text below.");
      };
      rec.start();
      setRecording(true);
      setVoiceStatus("Recording… automatic transcription is not connected. Keep the text box editable and add your details manually.");
    } catch {
      setVoiceStatus("Microphone access or transcription failed. No text was generated; please type your situation in the editable box.");
    }
  };

  const toggleEvidence = (id: string) => {
    setEvidenceChecked((current) =>
      current.includes(id) ? current.filter((item) => item !== id) : [...current, id],
    );
  };

  const addHearing = () => {
    if (!hearingDate || !hearingTitle.trim()) {
      show(t("Add both a date and hearing note.", "تاریخ اور سماعت کا نوٹ دونوں درج کریں۔"));
      return;
    }
    setHearings((current) => [
      ...current,
      { id: `USER-${Date.now()}`, date: hearingDate, title: hearingTitle.trim() },
    ]);
    setHearingDate("");
    setHearingTitle("");
  };

  const download = async () => {
    if (!canDraft(role)) {
      show(t("Word legal drafts are restricted to Advocate / Lawyer.", "ورڈ قانونی مسودہ صرف وکیل کے لیے ہے۔"));
      return;
    }
    if (!text.trim()) {
      show(t("Add case details before creating a draft.", "مسودے سے پہلے مقدمے کی تفصیل درج کریں۔"));
      return;
    }
    try {
      const { Document, Packer, Paragraph, HeadingLevel, TextRun } = await import("docx");
      const doc = new Document({
        sections: [
          {
            children: [
              new Paragraph({ text: `Adalat AI — ${draftType}`, heading: HeadingLevel.TITLE }),
              new Paragraph("Pakistan jurisdiction • DRAFT FOR ADVOCATE REVIEW • Not for filing"),
              new Paragraph({ text: "Bilingual awareness disclaimer", heading: HeadingLevel.HEADING_1 }),
              new Paragraph(GENERAL_DISCLAIMER_EN),
              new Paragraph(GENERAL_DISCLAIMER_UR),
              new Paragraph({ text: "Case narrative", heading: HeadingLevel.HEADING_1 }),
              new Paragraph(text),
              new Paragraph({ text: "Personal notes", heading: HeadingLevel.HEADING_1 }),
              new Paragraph(notes || "No notes added."),
              ...Object.entries(answers)
                .filter(([, answer]) => answer.trim())
                .flatMap(([question, answer]) => [
                  new Paragraph({ children: [new TextRun({ text: question, bold: true })] }),
                  new Paragraph(answer),
                ]),
              new Paragraph({ text: "Evidence readiness", heading: HeadingLevel.HEADING_1 }),
              ...guidance.evidence.map(
                (item) =>
                  new Paragraph(`${evidenceChecked.includes(item.id) ? "[Ready]" : "[Outstanding]"} ${item.en}`),
              ),
              new Paragraph({ text: "Hearing diary", heading: HeadingLevel.HEADING_1 }),
              ...hearings.map((hearing) => new Paragraph(`${hearing.date} — ${hearing.title}`)),
              new Paragraph({ text: "Source-linked references", heading: HeadingLevel.HEADING_1 }),
              ...guidance.tracks
                .filter((track) => track.referenceId)
                .map((track) => legalReferences.find((reference) => reference.id === track.referenceId))
                .filter((reference) => reference !== undefined)
                .flatMap((reference) => [
                  new Paragraph({ children: [new TextRun({ text: reference.citation, bold: true })] }),
                  new Paragraph(reference.summary),
                  new Paragraph(`${reference.sourceName}: ${reference.sourceUrl}`),
                ]),
              new Paragraph({ text: "Required advocate review", heading: HeadingLevel.HEADING_1 }),
              new Paragraph(
                "Counsel must confirm the parties, court, jurisdiction, dates, facts, current statutory amendments, applicable procedure, relief, verification and signatures before use. Illustrative analytics and SYN- records are synthetic samples, not legal evidence or court records.",
              ),
              new Paragraph("[Court / addressee: to be completed]"),
              new Paragraph("[Parties and addresses: to be completed]"),
              new Paragraph("[Grounds, relief, verification and signature: to be settled by counsel]"),
              new Paragraph(COPYRIGHT_NOTICE),
            ],
          },
        ],
      });
      const blob = await Packer.toBlob(doc);
      const url = URL.createObjectURL(blob);
      const anchor = document.createElement("a");
      anchor.href = url;
      anchor.download = `Adalat-AI-${draftType.replaceAll(" ", "-")}-draft.docx`;
      anchor.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      show(t("Word draft downloaded. Advocate review is required before use.", "ورڈ مسودہ ڈاؤن لوڈ ہوا۔ استعمال سے پہلے وکیل کی تصدیق لازم ہے۔"));
    } catch {
      show(t("The Word draft could not be created. Please try again.", "ورڈ مسودہ نہیں بن سکا۔ دوبارہ کوشش کریں۔"));
    }
  };

  const openReference = (referenceId: string) => {
    const reference = legalReferences.find((item) => item.id === referenceId);
    if (!reference) return;
    setReferenceInput(reference.citation);
    setReferenceResults([{ query: reference.citation, status: "VERIFIED", record: reference }]);
    setView("references");
  };

  const pageTitle = {
    answer: t("Your practical next steps", "آپ کے عملی اگلے اقدامات"),
    workspace: t("Case workspace", "مقدمہ ورک اسپیس"),
    references: t("Concise reference lookup", "مختصر قانونی حوالہ"),
    draft: t("Advocate document drafting", "وکیل دستاویز مسودہ"),
  }[view];

  return (
    <div className={submitted ? "app-shell" : "intake-shell"}>
      {!submitted ? (
        <main>
          <header className="intake-topbar">
            <Brand compact />
            <div className="intake-topbar-actions">
              <RoleSelector role={role} onChange={changeRole} />
              <LanguageSelector urdu={urdu} onChange={setUrdu} />
            </div>
          </header>
          <div className="intake-main">
            <div className="intake-intro">
              <span className="eyebrow">
                <ShieldCheck /> PAKISTAN · GENERAL LEGAL AWARENESS
              </span>
              <h1>{t("What happened? Start with your situation.", "کیا ہوا؟ اپنی صورتحال سے آغاز کریں۔")}</h1>
              <p>
                {t(
                  "Get a practical overview and an evidence checklist first. Add legal references only when you need them.",
                  "پہلے عملی جائزہ اور ثبوت کی فہرست حاصل کریں۔ قانونی حوالہ صرف ضرورت پر دیکھیں۔",
                )}
              </p>
            </div>
            <section className="intake-card" aria-label="Legal situation intake">
              <div className="intake-actions" aria-label="Input method">
                <Button variant={mode === "case" && !recording ? "secondary" : "outline"} onClick={record}>
                  {recording ? <Square /> : <Mic />}
                  {recording ? "Stop Voice" : "Voice"}
                </Button>
                <Button variant="outline" onClick={() => fileInput.current?.click()}>
                  <Upload />
                  Upload Doc/Memo
                </Button>
                <Button
                  variant={mode === "reference" ? "secondary" : "outline"}
                  onClick={() => setMode(mode === "reference" ? "case" : "reference")}
                  aria-pressed={mode === "reference"}
                >
                  <BookOpen />
                  Reference / Section
                </Button>
              </div>
              <input
                ref={fileInput}
                type="file"
                className="hidden"
                accept=".pdf,.doc,.docx,.png,.jpg,.jpeg,.wav,.mp3,.m4a,.ogg"
                onChange={(event) => {
                  const file = event.target.files?.[0];
                  if (!file) return;
                  setFileName(file.name);
                  setMode("case");
                  if (file.type.startsWith("audio/")) setAudioUrl(URL.createObjectURL(file));
                  setVoiceStatus("File selected. Automatic document extraction and transcription are not connected; type the relevant details in the editable box.");
                }}
              />
              {mode === "reference" ? (
                <div className="intake-reference-input">
                  <label htmlFor="initial-reference">Reference, section or citation</label>
                  <textarea
                    id="initial-reference"
                    value={referenceInput}
                    onChange={(event) => setReferenceInput(event.target.value)}
                    placeholder={role === "advocate" ? "489-F PPC, 512 CrPC\nOrder XXXVII CPC" : "Section 489-F PPC"}
                  />
                  <p>{role === "advocate" ? "Advocate batch lookup is available. Separate entries with commas or new lines." : "Only a short source-linked summary is returned—never a full book."}</p>
                </div>
              ) : (
                <>
                  <label htmlFor="case-text" className="intake-text-label">
                    {t("Describe your case or situation", "اپنا مقدمہ یا صورتحال لکھیں")}
                    <span>{t("Editable · English, Urdu or Roman Urdu", "قابل ترمیم · انگریزی، اردو یا رومن اردو")}</span>
                  </label>
                  <textarea
                    id="case-text"
                    className="intake-textarea"
                    value={text}
                    onChange={(event) => setText(event.target.value)}
                    placeholder="For example: Mera 200,000 ka cheque return ho gaya hai, main kya karun?"
                  />
                </>
              )}
              {(fileName || audioUrl) && (
                <div className="selected-file">
                  <FileCheck2 />
                  <span>{fileName || "Recorded case audio"}</span>
                  {audioUrl && <audio controls src={audioUrl} />}
                </div>
              )}
              <div className="voice-status" role="status">
                <AudioLines />
                <span>{voiceStatus}</span>
              </div>
              <div className="quick-scenarios">
                <span>{t("Or open a sample scenario", "یا نمونہ منظرنامہ کھولیں")}</span>
                <div>
                  {quickScenarios.map((scenario) => (
                    <Button key={scenario.label} variant="outline" size="sm" onClick={() => openScenario(scenario.text)}>
                      {urdu ? scenario.ur : scenario.label}
                      <ArrowRight />
                    </Button>
                  ))}
                </div>
              </div>
              <Button className="intake-submit" size="lg" onClick={submitCase}>
                {mode === "reference" ? <Search /> : <Sparkles />}
                {mode === "reference" ? "Find short summary" : t("Get practical overview", "عملی جائزہ حاصل کریں")}
                <ArrowRight />
              </Button>
            </section>
            <LegalDisclaimer compact />
            <LegalFooter onTerms={() => setTermsOpen(true)} />
          </div>
        </main>
      ) : (
        <>
          <aside className="sidebar">
            <Brand />
            <nav aria-label="Case workspace views">
              <div className="nav-label">{t("YOUR CASE", "آپ کا مقدمہ")}</div>
              {[
                { id: "answer" as View, icon: LayoutDashboard, label: t("Practical answer", "عملی جواب") },
                { id: "workspace" as View, icon: FolderOpen, label: t("Case workspace", "مقدمہ ورک اسپیس") },
                { id: "references" as View, icon: BookOpen, label: t("Reference lookup", "قانونی حوالہ") },
                { id: "draft" as View, icon: FileText, label: t("Legal drafter", "قانونی مسودہ") },
              ].map(({ id, icon: Icon, label }) => (
                <Button
                  key={id}
                  variant="ghost"
                  className="nav-item"
                  data-active={view === id}
                  onClick={() => setView(id)}
                  title={label}
                >
                  <Icon />
                  <span>{label}</span>
                  {id === "draft" && !canDraft(role) && <LockKeyhole className="nav-lock" />}
                </Button>
              ))}
            </nav>
            <div className="sidebar-bottom">
              <div className="jurisdiction-note">
                <div className="flex items-center gap-2 font-semibold">
                  <ShieldCheck size={14} className="text-primary" />
                  {t("Pakistan jurisdiction only", "صرف پاکستانی دائرہ اختیار")}
                </div>
                <p className="mt-2 text-muted-foreground leading-relaxed">
                  {role === "advocate" ? "Advocate batch lookup and Word drafts enabled." : "Personal notes, hearing diary and document checklist."}
                </p>
              </div>
              <Button variant="outline" className="w-full" onClick={newCase}>
                <Plus />
                {t("New situation", "نئی صورتحال")}
              </Button>
            </div>
          </aside>
          <main className="workspace">
            <header className="topbar">
              <div className="topbar-case-label">
                <span className="pill pill-neutral">SYN-CASE-001 · SYNTHETIC SAMPLE</span>
              </div>
              <div className="topbar-actions">
                <RoleSelector role={role} onChange={changeRole} />
                <LanguageSelector urdu={urdu} onChange={setUrdu} />
              </div>
            </header>
            <div className="content">
              <div className="page-heading">
                <div>
                  <h1>{pageTitle}</h1>
                  <p className="subtitle">
                    {view === "answer"
                      ? t("Actionable awareness first. Optional detail stays below.", "پہلے عملی آگاہی۔ اختیاری تفصیل نیچے ہے۔")
                      : view === "workspace"
                        ? t("Your notes, dates and documents—in one lightweight place.", "آپ کے نوٹس، تاریخیں اور دستاویزات ایک جگہ۔")
                        : view === "references"
                          ? t("Short source-linked summaries only. No full-book loading.", "صرف مختصر ماخذ والی خلاصے۔ مکمل کتاب نہیں۔")
                          : t("Advocate-only .docx export with mandatory review notices.", "صرف وکلا کے لیے .docx، لازمی نظرثانی کے ساتھ۔")}
                  </p>
                </div>
                <Button variant="outline" size="sm" onClick={newCase} className="heading-back">
                  <ArrowLeft />
                  {t("New intake", "نیا انٹیک")}
                </Button>
              </div>

              {view === "answer" && (
                <>
                  <section className="answer-overview">
                    <div className="answer-overview-top">
                      <span className="pill pill-green"><Gavel /> GENERAL AWARENESS</span>
                      <span className="answer-record-label">Direct answer · no follow-up required</span>
                    </div>
                    <h2>{urdu ? guidance.titleUr : guidance.title}</h2>
                    <p className="answer-summary">{urdu ? guidance.summaryUr : guidance.summary}</p>
                    <div className="case-excerpt">
                      <FileText />
                      <span>{text}</span>
                    </div>
                  </section>

                  <section className="action-section" aria-labelledby="action-tracks-title">
                    <div className="section-heading">
                      <h2 id="action-tracks-title">{t("What to consider now", "اب کیا کرنا ہے")}</h2>
                      <span className="pill pill-neutral">{guidance.tracks.length} practical points</span>
                    </div>
                    <div className="action-list">
                      {guidance.tracks.map((track) => {
                        const reference = legalReferences.find((item) => item.id === track.referenceId);
                        return (
                          <article className="action-item" key={track.title}>
                            <div>
                              <h3>{urdu ? track.titleUr : track.title}</h3>
                              <p>{urdu ? track.bodyUr : track.body}</p>
                              {reference && (
                                <Button variant="link" size="sm" onClick={() => openReference(reference.id)}>
                                  {reference.citation}
                                  <ArrowRight />
                                </Button>
                              )}
                            </div>
                          </article>
                        );
                      })}
                    </div>
                  </section>

                  <section className="evidence-section" aria-labelledby="evidence-title">
                    <div className="section-heading">
                      <div>
                        <h2 id="evidence-title">{t("Evidence Readiness Checklist", "ثبوت کی تیاری کی فہرست")}</h2>
                        <p>{t("Click each item as you collect it. This is your checklist, not a court assessment.", "ہر دستاویز تیار ہونے پر منتخب کریں۔ یہ عدالتی جائزہ نہیں۔")}</p>
                      </div>
                      <span className="readiness-count">{evidenceChecked.length}/{guidance.evidence.length} ready</span>
                    </div>
                    <div className="evidence-grid">
                      {guidance.evidence.map((item) => {
                        const checked = evidenceChecked.includes(item.id);
                        return (
                          <label className="evidence-item" data-checked={checked} key={item.id}>
                            <input type="checkbox" checked={checked} onChange={() => toggleEvidence(item.id)} />
                            <span className="evidence-check">{checked && <Check />}</span>
                            <span>{urdu ? item.ur : item.en}</span>
                          </label>
                        );
                      })}
                    </div>
                  </section>

                  <div className="optional-followup">
                    <div>
                      <CircleHelp />
                      <div>
                        <strong>{t("Want to add more context?", "مزید تفصیل شامل کرنا چاہتے ہیں؟")}</strong>
                        <p>{t("Optional questions come after your answer and checklist.", "اختیاری سوالات جواب اور فہرست کے بعد ہیں۔")}</p>
                      </div>
                    </div>
                    <Button variant="outline" onClick={() => setFollowUpOpen(true)}>
                      {t("Answer optional questions", "اختیاری سوالات کے جواب دیں")}
                    </Button>
                  </div>

                  <div className="analytics-toggle">
                  <Button variant="ghost" onClick={() => setShowAnalytics(!showAnalytics)} aria-expanded={showAnalytics}>
                      <Sparkles />
                      {showAnalytics ? "Hide illustrative analytics" : "Optional: view illustrative sample analytics"}
                    </Button>
                  </div>
                  {showAnalytics && (
                    <section className="sample-analytics">
                      <div className="section-heading">
                        <h2>{t("Illustrative litigation intelligence", "مثالی مقدمہ تجزیہ")}</h2>
                        <span className="pill pill-amber">ILLUSTRATIVE DATA · NOT A FORECAST</span>
                      </div>
                      <div className="analytics-grid">
                        <Panel title="Case outlook" icon={Sparkles} badge={<span className="pill pill-amber">SAMPLE</span>}>
                          <div className="gauge">
                            <svg viewBox="0 0 180 110" aria-label={`Illustrative win probability ${probability} percent`}>
                              <path className="gauge-track" d="M 15 94 A 75 75 0 0 1 165 94" pathLength="100" />
                              <path className="gauge-value" d="M 15 94 A 75 75 0 0 1 165 94" pathLength="100" strokeDasharray={`${probability} 100`} />
                            </svg>
                            <div className="gauge-label">
                              <strong>{probability}<span className="inline! text-xl!">%</span></strong>
                              <span>Illustrative win probability</span>
                            </div>
                          </div>
                          <p className="text-center text-[10px] text-muted-foreground">Synthetic example · no validated historical dataset connected.</p>
                          <div className="boost-area">
                            <strong className="text-[10px]">What-if sample evidence</strong>
                            {["Add certified document copy", "Add independent witness"].map((label, index) => (
                              <label className="boost-label" key={label}>
                                <input
                                  type="checkbox"
                                  checked={boosts.includes(String(index))}
                                  onChange={(event) =>
                                    setBoosts((current) =>
                                      event.target.checked ? [...current, String(index)] : current.filter((item) => item !== String(index)),
                                    )
                                  }
                                />
                                {label}<span className="text-success ml-auto">+4%</span>
                              </label>
                            ))}
                          </div>
                        </Panel>
                        <Panel title="Synthetic precedent samples" icon={Clock3} badge={<span className="pill pill-neutral">NOT CITABLE</span>}>
                          <div className="timeline">
                            {[
                              ["SYN-2024-001", "Property title declaration", "Synthetic civil-law training example"],
                              ["SYN-2022-002", "Injunction over disputed property", "Synthetic procedure example"],
                              ["SYN-2020-003", "Unproven ownership claim", "Synthetic evidence example"],
                            ].map(([id, title, description]) => (
                              <div className="timeline-item" key={id}>
                                <span className="timeline-date">{id} · SYNTHETIC / SAMPLE</span>
                                <h3>{title}</h3>
                                <p>{description}</p>
                              </div>
                            ))}
                          </div>
                          <p className="text-[10px] text-muted-foreground">These are not real court records, judgments or prior judge decisions.</p>
                        </Panel>
                        <Panel title="Lightweight law references" icon={BookOpen}>
                          {guidance.kind === "cheque" ? (
                            legalReferences.map((reference) => (
                              <div className="law-item" key={reference.id}>
                                <h3>{reference.citation}</h3>
                                <p>{reference.summary}</p>
                                <Button variant="link" size="sm" onClick={() => openReference(reference.id)}>Short summary <ArrowRight /></Button>
                              </div>
                            ))
                          ) : (
                            <div className="empty-state">
                              <BookOpen />
                              <p>No citation is suggested without a verified matching reference.</p>
                              <Button variant="outline" size="sm" onClick={() => setView("references")}>Open reference lookup</Button>
                            </div>
                          )}
                        </Panel>
                      </div>
                    </section>
                  )}
                </>
              )}

              {view === "workspace" && (
                <div className="case-workspace-grid">
                  <Panel title="Personal case notes" icon={NotebookPen} badge={<span className="pill pill-neutral">BROWSER SESSION</span>}>
                    <label htmlFor="personal-notes" className="field-label">Private working notes</label>
                    <textarea
                      id="personal-notes"
                      className="case-text notes-area"
                      value={notes}
                      onChange={(event) => setNotes(event.target.value)}
                      placeholder="Add facts to confirm, questions for your advocate, or a timeline of events…"
                    />
                    <div className="panel-action-row">
                      <span>Nothing is sent to a server in this sample edition.</span>
                      <Button size="sm" onClick={() => show("Notes retained for this browser session.")}><Check /> Save notes</Button>
                    </div>
                  </Panel>
                  <Panel title="Key dates & hearing diary" icon={CalendarDays} badge={<span className="pill pill-neutral">{hearings.length} ENTRIES</span>}>
                    <div className="hearing-list">
                      {hearings.map((hearing) => (
                        <article className="hearing-item" key={hearing.id}>
                          <div className="hearing-date"><CalendarDays /><strong>{hearing.date}</strong></div>
                          <p>{hearing.title}</p>
                          <span className={`pill ${hearing.synthetic ? "pill-amber" : "pill-green"}`}>
                            {hearing.synthetic ? `${hearing.id} · SYNTHETIC SAMPLE` : "YOUR ENTRY"}
                          </span>
                        </article>
                      ))}
                    </div>
                    <div className="diary-form">
                      <label htmlFor="hearing-date">Date</label>
                      <input id="hearing-date" type="date" value={hearingDate} onChange={(event) => setHearingDate(event.target.value)} />
                      <label htmlFor="hearing-title">Hearing / key-date note</label>
                      <input id="hearing-title" value={hearingTitle} onChange={(event) => setHearingTitle(event.target.value)} placeholder="For example: next hearing" />
                      <Button size="sm" onClick={addHearing}><Plus /> Add date</Button>
                    </div>
                  </Panel>
                  <Panel title="Document checklist" icon={ListChecks} badge={<span className="pill pill-green">{evidenceChecked.length}/{guidance.evidence.length} READY</span>}>
                    <div className="workspace-document-list">
                      {guidance.evidence.map((item) => (
                        <label key={item.id}>
                          <input type="checkbox" checked={evidenceChecked.includes(item.id)} onChange={() => toggleEvidence(item.id)} />
                          <span>{urdu ? item.ur : item.en}</span>
                        </label>
                      ))}
                    </div>
                  </Panel>
                  <Panel title="Law references" icon={BookOpen} badge={<span className="pill pill-neutral">SECONDARY</span>}>
                    <p className="secondary-reference-copy">Keep your notes and dates first. Open only the short references you need.</p>
                    <Button variant="outline" onClick={() => setView("references")}><Search /> Open concise lookup</Button>
                  </Panel>
                </div>
              )}

              {view === "references" && (
                <Panel
                  title={role === "advocate" ? "Advocate batch reference lookup" : "Short statutory summary"}
                  icon={BookOpen}
                  badge={<span className="pill pill-green">SOURCE-LINKED ONLY</span>}
                >
                  <div className="reference-integrity-note"><ShieldCheck /> VERIFIED means the short summary matches a named source record. It does not replace current-amendment or case-specific review.</div>
                  <ReferenceLookup role={role} value={referenceInput} results={referenceResults} urdu={urdu} onChange={setReferenceInput} onSearch={performLookup} />
                </Panel>
              )}

              {view === "draft" && (
                <Panel title="Legal document drafter" icon={FileText} badge={<span className="pill pill-neutral"><LockKeyhole /> ADVOCATE ONLY</span>}>
                  {!canDraft(role) ? (
                    <div className="locked-draft">
                      <div className="lock-icon"><LockKeyhole /></div>
                      <h3>Word legal draft export is role restricted</h3>
                      <p>General Public can use notes, hearing dates and evidence checklists. Only Advocate / Lawyer can export .docx legal drafts.</p>
                      <Button variant="outline" onClick={() => changeRole("advocate")}><Scale /> Switch to Advocate / Lawyer</Button>
                    </div>
                  ) : (
                    <div className="draft-layout">
                      <div>
                        <label htmlFor="draft-type" className="field-label">Document type</label>
                        <select id="draft-type" className="select-field" value={draftType} onChange={(event) => setDraftType(event.target.value)}>
                          {["Legal Notice", "Plaint", "Written Statement", "Bail Application"].map((type) => <option key={type}>{type}</option>)}
                        </select>
                        <Button onClick={download}><Download /> Generate Word draft <span>.docx</span></Button>
                        <p className="draft-note">Generated locally in your browser. Includes both required disclaimers. Advocate verification is mandatory before filing or use.</p>
                      </div>
                      <div className="draft-review-card">
                        <ShieldCheck />
                        <h3>Review before use</h3>
                        <p>Parties, court, jurisdiction, dates, facts, current amendments, procedure, relief, verification and signatures must be settled by counsel.</p>
                      </div>
                    </div>
                  )}
                </Panel>
              )}

              <LegalDisclaimer />
              <LegalFooter onTerms={() => setTermsOpen(true)} />
            </div>
          </main>
        </>
      )}

      {missingReferences.length > 0 && (
        <Modal title="Refusal / Record Not Found" onClose={() => setMissingReferences([])} className="refusal-modal">
          <div className="refusal-symbol"><CircleAlert /></div>
          <p className="refusal-lead">No verified record exists in the connected source list for:</p>
          <ul className="not-found-list">
            {missingReferences.map((reference) => <li key={reference}>{reference}</li>)}
          </ul>
          <p><strong>No unverified citation, book reference or prior ruling was generated.</strong></p>
          <p lang="ur" dir="rtl" className="urdu-text refusal-urdu">
            کوئی تصدیق شدہ ریکارڈ نہیں ملا۔ رومن اردو: تصدیق شدہ ماخذ میں یہ حوالہ نہیں ملا، اس لیے کوئی غیر تصدیق شدہ دفعہ، کتابی حوالہ یا عدالتی فیصلہ تیار نہیں کیا گیا۔
          </p>
          <Button className="w-full" onClick={() => setMissingReferences([])}>Close and enter another reference</Button>
        </Modal>
      )}

      {termsOpen && (
        <Modal title="Terms of Use & Anti-Scraping Notice" onClose={() => setTermsOpen(false)} className="terms-modal">
          <div className="terms-content">
            <h3>General awareness only</h3>
            <p>{GENERAL_DISCLAIMER_EN}</p>
            <p lang="ur" dir="rtl" className="urdu-text">{GENERAL_DISCLAIMER_UR}</p>
            <h3>Reference integrity</h3>
            <p>Adalat AI does not invent missing statutes, citations or judicial decisions. Sample analytics and every SYN- record are synthetic and must not be presented as court evidence.</p>
            <h3>Acceptable use</h3>
            <p>You may use the interface for lawful awareness and your own case organisation. Do not submit another person’s confidential information without authority. Advocate drafts require independent professional review.</p>
            <h3>Copyright & anti-scraping</h3>
            <p>{COPYRIGHT_NOTICE}</p>
            <p>Automated extraction, bulk copying, scraping, reverse engineering, bypassing access controls, and commercial redistribution of the service, its original interface, or proprietary architecture are prohibited without written authorisation. Statutory texts and linked third-party sources remain subject to their own terms.</p>
          </div>
          <Button className="w-full" onClick={() => setTermsOpen(false)}>I understand</Button>
        </Modal>
      )}

      {followUpOpen && (
        <Modal title="Optional case context" onClose={() => setFollowUpOpen(false)}>
          <p className="modal-intro">Your practical answer and checklist are already available. These questions are optional.</p>
          {followUpQuestions.map((question, index) => (
            <div key={question}>
              <label htmlFor={`follow-up-${index}`} className="field-label">{index + 1}. {urdu ? followUpQuestionsUr[index] : question}</label>
              <textarea
                id={`follow-up-${index}`}
                className="question-input min-h-16"
                value={answers[question] ?? ""}
                onChange={(event) => setAnswers((current) => ({ ...current, [question]: event.target.value }))}
              />
            </div>
          ))}
          <Button className="w-full" onClick={() => { setFollowUpOpen(false); show("Optional context saved for this browser session."); }}>
            <Check /> Save optional context
          </Button>
        </Modal>
      )}

      {notice && <div role="status" className="notice">{notice}</div>}
    </div>
  );
}
