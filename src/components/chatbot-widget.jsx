import { useEffect, useRef, useState } from 'react'

import { AnimatePresence, motion, useReducedMotion } from 'framer-motion'
import {
  AlertCircle,
  Bot,
  Loader2,
  MessageCircle,
  RefreshCw,
  Send,
  ShieldCheck,
  X,
} from 'lucide-react'

import { sendChatMessage } from '@/lib/api/chatbot.server-fns'
import { errorMessage } from '@/lib/error-message'
import { stateChange } from '@/lib/motion'

const MAX_MESSAGE_LENGTH = 1000
const PANEL_MAX_WIDTH = 390
const PANEL_MAX_HEIGHT = 544
const PANEL_MIN_MARGIN = 16
const BUBBLE_GAP = 12
const DRAG_THRESHOLD = 4
const MOBILE_NAV_BREAKPOINT = 1024
const BOTTOM_NAV_SELECTOR = '[data-mobile-bottom-nav]'

function clamp(value, min, max) {
  return Math.min(Math.max(value, min), Math.max(min, max))
}

function getEdgeMargin() {
  if (typeof window === 'undefined') return 24
  return window.innerWidth >= 640 ? 24 : 16
}

// Area bawah yang ditempati bottom navigation (termasuk lingkaran terangkat dan jarak aman).
function getBottomReserve() {
  if (typeof window === 'undefined' || window.innerWidth >= MOBILE_NAV_BREAKPOINT) return 0
  const nav = document.querySelector(BOTTOM_NAV_SELECTOR)
  if (!nav) return 0
  const rect = nav.getBoundingClientRect()
  return rect.height > 0 ? Math.max(0, window.innerHeight - rect.top) : 0
}

// Panel diletakkan di sisi bubble yang punya ruang paling besar dan tidak menutupi bubble
// maupun bottom navigation.
function getPanelBox(rect) {
  const vw = window.innerWidth
  const bottomLimit = window.innerHeight - getBottomReserve()
  const margin = PANEL_MIN_MARGIN
  const width = Math.min(PANEL_MAX_WIDTH, vw - margin * 2)
  const spaceAbove = rect.top - margin - BUBBLE_GAP
  const spaceBelow = bottomLimit - rect.bottom - margin - BUBBLE_GAP
  const placeAbove = spaceAbove >= spaceBelow
  const available = Math.max(0, placeAbove ? spaceAbove : spaceBelow)
  const height = Math.max(160, Math.min(PANEL_MAX_HEIGHT, available))
  const left = clamp(rect.right - width, margin, Math.max(margin, vw - width - margin))
  const top = placeAbove
    ? Math.max(margin, rect.top - BUBBLE_GAP - height)
    : Math.min(rect.bottom + BUBBLE_GAP, Math.max(margin, bottomLimit - margin - height))
  return { left, top, width, height }
}

const WELCOME_MESSAGES = {
  customer:
    'Halo! Saya LaundryHub Assistant untuk Klinik Laundry. Saya siap membantu informasi layanan, daftar harga, estimasi waktu, prosedur walk-in, dan cara cek status cucian Anda.',
  employee:
    'Halo! Saya LaundryHub Assistant. Saya dapat membantu panduan operasional karyawan: membuat akun pelanggan, mencatat pesanan walk-in, memperbarui status laundry, dan mencatat pembayaran.',
}

const SUGGESTED_QUESTIONS = {
  customer: [
    'Layanan laundry apa saja yang tersedia?',
    'Berapa harga Laundry Reguler dan Express?',
    'Bagaimana cara memesan laundry?',
    'Bagaimana cara cek status cucian saya?',
  ],
  employee: [
    'Bagaimana cara membuat akun pelanggan baru?',
    'Bagaimana cara mencatat pesanan walk-in?',
    'Bagaimana alur pembaruan status laundry?',
    'Bagaimana cara mencatat pembayaran pelanggan?',
  ],
}

export function ChatbotWidget({ role }) {
  const isAllowedRole = role === 'customer' || role === 'employee'
  const [open, setOpen] = useState(false)
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [errorInfo, setErrorInfo] = useState(null)
  const [position, setPosition] = useState(null)
  const [dragging, setDragging] = useState(false)
  const [panelBox, setPanelBox] = useState(null)
  const [viewport, setViewport] = useState(() => ({
    width: typeof window === 'undefined' ? 0 : window.innerWidth,
    height: typeof window === 'undefined' ? 0 : window.innerHeight,
  }))
  const [messages, setMessages] = useState(() => [
    {
      id: 'welcome',
      sender: 'assistant',
      text: WELCOME_MESSAGES[role] ?? WELCOME_MESSAGES.customer,
      mode: 'welcome',
    },
  ])

  const reduceMotion = useReducedMotion()
  const scrollEndRef = useRef(null)
  const inputRef = useRef(null)
  const bubbleRef = useRef(null)
  const dragCleanupRef = useRef(null)
  const suppressClickUntilRef = useRef(0)
  const nextIdRef = useRef(1)

  function createMessageId(prefix) {
    const seq = nextIdRef.current
    nextIdRef.current += 1
    return `${prefix}-${seq}`
  }

  useEffect(() => {
    if (!open) return
    scrollEndRef.current?.scrollIntoView({ behavior: reduceMotion ? 'auto' : 'smooth' })
  }, [messages, loading, open, reduceMotion])

  useEffect(() => {
    if (!open) return undefined
    inputRef.current?.focus()
    const handleKeyDown = (event) => {
      if (event.key === 'Escape') {
        setOpen(false)
        bubbleRef.current?.focus()
      }
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [open])

  useEffect(() => {
    if (typeof window === 'undefined') return undefined
    const handleResize = () => {
      setViewport({ width: window.innerWidth, height: window.innerHeight })
    }
    window.addEventListener('resize', handleResize)
    return () => window.removeEventListener('resize', handleResize)
  }, [])

  // Jaga bubble tetap di dalam viewport saat ukuran layar atau label tombol berubah.
  useEffect(() => {
    if (!position) return
    const el = bubbleRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const margin = getEdgeMargin()
    const x = clamp(position.x, margin, window.innerWidth - rect.width - margin)
    const maxY = Math.max(margin, window.innerHeight - rect.height - margin - getBottomReserve())
    const y = clamp(position.y, margin, maxY)
    if (x !== position.x || y !== position.y) setPosition({ x, y })
  }, [open, position, viewport.width, viewport.height])

  // Panel mengikuti posisi bubble dan memilih sisi yang cukup untuk menampungnya.
  useEffect(() => {
    if (!open) return
    const el = bubbleRef.current
    if (!el) return
    setPanelBox(getPanelBox(el.getBoundingClientRect()))
  }, [open, position, viewport.width, viewport.height])

  useEffect(() => () => dragCleanupRef.current?.(), [])

  if (!isAllowedRole) return null

  const suggestions = SUGGESTED_QUESTIONS[role] ?? SUGGESTED_QUESTIONS.customer

  async function submitMessage(rawText) {
    const trimmed = rawText.trim()
    if (!trimmed || loading) return

    setErrorInfo(null)
    setInput('')
    const userMsg = {
      id: createMessageId('user'),
      sender: 'user',
      text: trimmed,
    }
    setMessages((prev) => [...prev, userMsg])
    setLoading(true)

    try {
      const response = await sendChatMessage({ data: { message: trimmed } })
      setMessages((prev) => [
        ...prev,
        {
          id: createMessageId('assistant'),
          sender: 'assistant',
          text: response.reply,
          mode: response.mode,
        },
      ])
    } catch (err) {
      setErrorInfo({
        message: errorMessage(err, 'Gagal menghubungi LaundryHub Assistant.'),
        retryText: trimmed,
      })
    } finally {
      setLoading(false)
    }
  }

  function handleFormSubmit(event) {
    event.preventDefault()
    submitMessage(input)
  }

  function handleRetry() {
    if (!errorInfo?.retryText || loading) return
    const textToRetry = errorInfo.retryText
    setErrorInfo(null)
    setLoading(true)
    sendChatMessage({ data: { message: textToRetry } })
      .then((response) => {
        setMessages((prev) => [
          ...prev,
          {
            id: createMessageId('assistant'),
            sender: 'assistant',
            text: response.reply,
            mode: response.mode,
          },
        ])
      })
      .catch((err) => {
        setErrorInfo({
          message: errorMessage(err, 'Gagal menghubungi LaundryHub Assistant.'),
          retryText: textToRetry,
        })
      })
      .finally(() => {
        setLoading(false)
      })
  }

  function handleToggle() {
    if (Date.now() < suppressClickUntilRef.current) return
    if (!open) {
      const el = bubbleRef.current
      if (el) setPanelBox(getPanelBox(el.getBoundingClientRect()))
    }
    setOpen((prev) => !prev)
  }

  function handlePointerDown(event) {
    if (event.pointerType === 'mouse' && event.button !== 0) return
    const el = bubbleRef.current
    if (!el) return

    dragCleanupRef.current?.()

    const rect = el.getBoundingClientRect()
    const startX = event.clientX
    const startY = event.clientY
    const originX = rect.left
    const originY = rect.top
    const pointerId = event.pointerId
    let moved = false

    const cleanup = () => {
      window.removeEventListener('pointermove', handleMove)
      window.removeEventListener('pointerup', finish)
      window.removeEventListener('pointercancel', finish)
      dragCleanupRef.current = null
    }

    const handleMove = (moveEvent) => {
      if (moveEvent.pointerId !== pointerId) return
      const dx = moveEvent.clientX - startX
      const dy = moveEvent.clientY - startY
      if (!moved && Math.hypot(dx, dy) < DRAG_THRESHOLD) return
      moved = true
      if (moveEvent.cancelable) moveEvent.preventDefault()
      setDragging(true)
      const margin = getEdgeMargin()
      const maxX = Math.max(margin, window.innerWidth - rect.width - margin)
      const maxY = Math.max(margin, window.innerHeight - rect.height - margin - getBottomReserve())
      setPosition({
        x: clamp(originX + dx, margin, maxX),
        y: clamp(originY + dy, margin, maxY),
      })
    }

    const finish = (finishEvent) => {
      if (finishEvent.pointerId !== pointerId) return
      cleanup()
      setDragging(false)
      if (moved) suppressClickUntilRef.current = Date.now() + 150
    }

    dragCleanupRef.current = cleanup
    window.addEventListener('pointermove', handleMove)
    window.addEventListener('pointerup', finish)
    window.addEventListener('pointercancel', finish)
  }

  return (
    <>
      <AnimatePresence>
        {open ? (
          <motion.section
            id="chatbot-panel"
            role="dialog"
            aria-label="LaundryHub Assistant"
            initial={reduceMotion ? { opacity: 1 } : { opacity: 0, y: 12, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reduceMotion ? { opacity: 0 } : { opacity: 0, y: 12, scale: 0.97 }}
            transition={stateChange}
            style={
              panelBox
                ? {
                    left: panelBox.left,
                    top: panelBox.top,
                    width: panelBox.width,
                    height: panelBox.height,
                  }
                : { visibility: 'hidden' }
            }
            className="fixed z-40 flex flex-col overflow-hidden rounded-2xl border border-line bg-surface shadow-overlay"
          >
            {/* Header */}
            <header className="flex items-center justify-between gap-3 border-b border-line bg-brand px-4 py-3 text-white">
              <div className="flex min-w-0 items-center gap-2.5">
                <span className="grid size-9 shrink-0 place-items-center rounded-xl bg-white/15">
                  <Bot aria-hidden="true" className="size-5" />
                </span>
                <div className="min-w-0">
                  <h2 className="truncate text-sm font-bold leading-tight">
                    LaundryHub Assistant
                  </h2>
                  <p className="truncate text-xs text-white/85">
                    Klinik Laundry • {role === 'employee' ? 'Panduan Karyawan' : 'Bantuan Pelanggan'}
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setOpen(false)}
                aria-label="Tutup asisten chat"
                className="grid size-8 shrink-0 place-items-center rounded-lg text-white/90 transition-colors hover:bg-white/15 hover:text-white"
              >
                <X aria-hidden="true" className="size-4" />
              </button>
            </header>

            {/* Privacy Notice */}
            <div className="flex items-start gap-2 border-b border-line bg-canvas px-3.5 py-2 text-[11px] leading-snug text-muted">
              <ShieldCheck aria-hidden="true" className="mt-0.5 size-3.5 shrink-0 text-brand" />
              <span>
                Jangan bagikan kata sandi, OTP, atau data pribadi. Asisten tidak mengakses data pesanan pribadi Anda.
              </span>
            </div>

            {/* Messages */}
            <div
              data-lenis-prevent
              className="flex-1 space-y-3 overflow-y-auto px-3.5 py-3 text-sm"
            >
              {messages.map((msg) => {
                const isUser = msg.sender === 'user'
                return (
                  <div
                    key={msg.id}
                    className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}
                  >
                    <div
                      className={`max-w-[85%] whitespace-pre-line rounded-2xl px-3.5 py-2.5 leading-relaxed ${
                        isUser
                          ? 'rounded-br-sm bg-brand text-white'
                          : 'rounded-bl-sm border border-line bg-canvas text-ink'
                      }`}
                    >
                      {msg.text}
                      {!isUser && msg.mode === 'fallback' ? (
                        <span className="mt-1.5 block text-[10px] font-medium text-muted">
                          Mode FAQ Lokal
                        </span>
                      ) : null}
                    </div>
                  </div>
                )
              })}

              {/* Suggested questions (shown when only welcome message is present) */}
              {messages.length === 1 && !loading ? (
                <div className="space-y-1.5 pt-1">
                  <p className="text-xs font-semibold text-muted">Pertanyaan cepat:</p>
                  <div className="flex flex-wrap gap-1.5">
                    {suggestions.map((q) => (
                      <button
                        key={q}
                        type="button"
                        onClick={() => submitMessage(q)}
                        className="rounded-lg border border-control bg-surface px-2.5 py-1.5 text-left text-xs font-medium text-ink transition-colors hover:border-brand hover:bg-brand-container/40 hover:text-brand-on-container"
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}

              {loading ? (
                <div className="flex justify-start">
                  <div className="inline-flex items-center gap-2 rounded-2xl rounded-bl-sm border border-line bg-canvas px-3.5 py-2.5 text-xs text-muted">
                    <Loader2 aria-hidden="true" className="size-3.5 animate-spin text-brand" />
                    <span>Mengetik jawaban...</span>
                  </div>
                </div>
              ) : null}

              {errorInfo ? (
                <div className="rounded-xl border border-danger/30 bg-danger-container/40 p-3 text-xs text-danger-on-container">
                  <div className="flex items-start gap-2">
                    <AlertCircle aria-hidden="true" className="mt-0.5 size-4 shrink-0 text-danger" />
                    <div className="min-w-0 flex-1 space-y-2">
                      <p>{errorInfo.message}</p>
                      <button
                        type="button"
                        onClick={handleRetry}
                        className="inline-flex items-center gap-1.5 rounded-md border border-danger/30 bg-surface px-2.5 py-1 font-semibold text-ink transition-colors hover:bg-canvas"
                      >
                        <RefreshCw aria-hidden="true" className="size-3" />
                        Coba lagi
                      </button>
                    </div>
                  </div>
                </div>
              ) : null}

              <div ref={scrollEndRef} />
            </div>

            {/* Input Form */}
            <form
              onSubmit={handleFormSubmit}
              className="border-t border-line bg-surface p-3"
            >
              <div className="flex items-center gap-2">
                <input
                  ref={inputRef}
                  type="text"
                  value={input}
                  maxLength={MAX_MESSAGE_LENGTH}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Tulis pertanyaan Anda..."
                  aria-label="Tulis pesan untuk LaundryHub Assistant"
                  disabled={loading}
                  className="h-10 min-w-0 flex-1 rounded-[10px] border border-control bg-canvas px-3 text-sm text-ink placeholder:text-muted focus:border-brand focus:outline-none disabled:opacity-60"
                />
                <button
                  type="submit"
                  disabled={loading || !input.trim()}
                  aria-label="Kirim pesan"
                  className="grid size-10 shrink-0 place-items-center rounded-[10px] bg-brand text-white transition-colors hover:bg-brand-dark disabled:cursor-not-allowed disabled:bg-brand-container disabled:text-brand-on-container"
                >
                  <Send aria-hidden="true" className="size-4" />
                </button>
              </div>
              <div className="mt-1 flex justify-end text-[10px] text-muted">
                {input.length}/{MAX_MESSAGE_LENGTH}
              </div>
            </form>
          </motion.section>
        ) : null}
      </AnimatePresence>

      {/* Floating Toggle Button — dapat digeser agar tidak menutupi konten */}
      <button
        ref={bubbleRef}
        type="button"
        onPointerDown={handlePointerDown}
        onClick={handleToggle}
        aria-expanded={open}
        aria-controls="chatbot-panel"
        aria-label={open ? 'Tutup LaundryHub Assistant' : 'Buka LaundryHub Assistant'}
        style={position ? { left: position.x, top: position.y } : undefined}
        className={`fixed z-50 inline-flex h-12 touch-none select-none items-center gap-2 rounded-full border border-brand-dark/25 bg-brand px-4 text-sm font-semibold text-white shadow-overlay transition-colors hover:bg-brand-dark active:bg-brand-dark ${
          dragging ? 'cursor-grabbing' : 'cursor-grab'
        } ${position ? '' : 'bottom-[var(--mobile-nav-clearance)] right-4 sm:right-6 lg:bottom-6 lg:right-6'}`}
      >
        {open ? (
          <X aria-hidden="true" className="size-5" />
        ) : (
          <MessageCircle aria-hidden="true" className="size-5" />
        )}
        <span className="hidden sm:inline">{open ? 'Tutup' : 'Tanya Asisten'}</span>
      </button>
    </>
  )
}
