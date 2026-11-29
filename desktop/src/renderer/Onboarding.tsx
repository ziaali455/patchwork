import { useEffect, useRef, useState } from 'react'
import type { CSSProperties, ReactNode } from 'react'
import { ArrowLeft, ArrowRight, Box, ExternalLink, KeyRound, Sparkles, WandSparkles, X } from 'lucide-react'
import logo from '../../../logos/patchwork-logo.svg'
import { studyUrl } from '../shared/links'

export type OnboardingDestination = 'Models' | 'Editor settings' | 'Edit'

const seenKey = 'patchwork.onboardingSeen'

export function onboardingSeen() {
  try {
    return localStorage.getItem(seenKey) === '1'
  } catch {
    return false
  }
}

function markSeen() {
  try {
    localStorage.setItem(seenKey, '1')
  } catch {
    // Without storage the tour simply shows again on the next launch.
  }
}

const vars = (values: Record<string, string | number>) => values as CSSProperties

// A grid of dots standing in for a model's weights. `changed` lists the dots an edit touches.
function Weights({ changed = [] }: { changed?: number[] }) {
  return <div className="ob-weights" aria-hidden>
    {Array.from({ length: 96 }, (_, i) => <span key={i} className={changed.includes(i) ? 'changed' : ''}
      style={vars({ '--i': i, '--d': `${((i * 37) % 23) * 0.11}s` })} />)}
  </div>
}

function WelcomeArt() {
  return <div className="ob-art ob-welcome" aria-hidden>
    <div className="ob-ring" /><div className="ob-ring two" />
    <img src={logo} alt="" />
  </div>
}

function LoopArt() {
  const line = 'Wait, let me check…'
  return <div className="ob-art ob-loop" aria-hidden>
    <div className="ob-chip"><Box size={22} /><span>Small model</span></div>
    <div className="ob-bubble">
      <p className="ob-question">How many muffins are left?</p>
      <div className="ob-scroll"><div>{[0, 1, 2, 3, 4, 5].map(i => <p key={i}>{i % 2 ? 'So 24 × ¾ is 18…' : line}</p>)}</div></div>
      <span className="ob-limit">Ran out of room, no answer</span>
    </div>
  </div>
}

function WeightsArt() {
  return <div className="ob-art ob-dials" aria-hidden>
    <Weights />
    <p className="ob-caption">Millions of numbers, each one a tiny dial</p>
  </div>
}

function StudyArt() {
  return <div className="ob-art ob-study" aria-hidden>
    <div className="ob-editor"><Sparkles size={18} /><span>Smarter model</span></div>
    <div className="ob-beam" />
    <Weights changed={[14, 29, 51, 66, 83]} />
    <div className="ob-stat"><strong>0.016%</strong><span>of the weights changed</span></div>
  </div>
}

function CycleArt() {
  const steps = ['Try practice questions', 'Adjust a few weights', 'Check the score', 'Keep what helps']
  return <div className="ob-art ob-cycle" aria-hidden>
    <div className="ob-orbit" />
    {steps.map((step, i) => <div key={step} className="ob-step" style={vars({ '--i': i })}>
      <span>{i + 1}</span>{step}
    </div>)}
    <div className="ob-hub"><WandSparkles size={20} /></div>
  </div>
}

function PatchArt() {
  const patches = ['Finishes math answers', 'Shows its work', 'Answers in English']
  return <div className="ob-art ob-patches" aria-hidden>
    {patches.map((name, i) => <div key={name} className="ob-patch" style={vars({ '--i': i })}>
      <b>Patch {i + 1}</b><span>{name}</span><small>{[48, 31, 62][i]} KB</small>
    </div>)}
    <div className="ob-base"><Box size={18} /><b>Your original model</b><small>Never overwritten</small></div>
  </div>
}

function CompareArt() {
  return <div className="ob-art ob-compare" aria-hidden>
    <div className="ob-pane before">
      <header>Original</header>
      <p>Wait, let me check that again… Wait, let me check…</p>
      <span className="ob-tag bad">No answer</span>
    </div>
    <div className="ob-pane after">
      <header>Patch 1</header>
      <p className="ob-typed"><b>3</b> muffins left.</p>
      <span className="ob-tag good">Answered</span>
    </div>
  </div>
}

type Slide = { title: string; art: ReactNode; body: ReactNode }

const slides: Slide[] = [
  {
    title: 'Welcome to Patchwork',
    art: <WelcomeArt />,
    body: <p>Patchwork helps you make a small AI model, one that runs right on your own computer, better at a specific job.
      No coding or AI experience needed. This quick tour explains how.</p>,
  },
  {
    title: 'Small models are handy, but they slip up',
    art: <LoopArt />,
    body: <p>A <b>local model</b> runs on your computer, so it’s private and free to use. Because it’s small, it picks up bad
      habits, like getting stuck repeating itself on a math problem and never giving an answer.</p>,
  },
  {
    title: 'What’s inside a model',
    art: <WeightsArt />,
    body: <p>Every AI model is made of millions of numbers called <b>weights</b>. Think of them as tiny dials. Together, their
      settings decide how the model answers. Changing them normally takes huge amounts of data and computing power.</p>,
  },
  {
    title: 'A shortcut, discovered at MIT',
    art: <StudyArt />,
    body: <>
      <p>A recent MIT study found a shortcut: a larger, smarter model, like Claude or GPT, can look inside a small model and
        turn just a handful of its dials. In the study, this stopped a small model from looping on math problems while
        changing only 0.016% of its weights.</p>
      <a className="ob-cite" href={studyUrl} target="_blank" rel="noreferrer">
        Takehi et al., “Sparks of Weight-Space Programming,” MIT CSAIL, 2026 <ExternalLink size={13} />
      </a>
    </>,
  },
  {
    title: 'Patchwork does this for you',
    art: <CycleArt />,
    body: <p>You describe the change you want in plain English. The smarter model then tests your small model on practice
      questions, adjusts a few weights, and checks whether it improved. It keeps the changes that help and undoes the ones
      that don’t.</p>,
  },
  {
    title: 'Each improved version is a patch',
    art: <PatchArt />,
    body: <p>We call each improved version a <b>patch</b>. A patch only records the dials that changed, so it’s a tiny file
      instead of a whole new model. Your original model stays untouched, and you can keep as many patches as you like.</p>,
  },
  {
    title: 'Switch versions on the fly',
    art: <CompareArt />,
    body: <p>In the <b>Playground</b>, ask a question and see your original model and any patch answer side by side. Keep the
      versions that work, and export one as a full model whenever you’re ready.</p>,
  },
]

const setup: { step: string; detail: string; destination: OnboardingDestination; icon: ReactNode }[] = [
  { step: 'Pick a small model', detail: 'Download one in Models, such as Qwen3.5-0.8B.', destination: 'Models', icon: <Box size={16} /> },
  { step: 'Connect a smarter model', detail: 'Add an Anthropic or OpenAI API key in Editor settings.', destination: 'Editor settings', icon: <KeyRound size={16} /> },
  { step: 'Describe what to improve', detail: 'Write a goal in Edit, then compare the result in the Playground.', destination: 'Edit', icon: <WandSparkles size={16} /> },
]

export function Onboarding({ onClose }: { onClose(destination?: OnboardingDestination): void }) {
  const [index, setIndex] = useState(0)
  const [direction, setDirection] = useState<'forward' | 'back'>('forward')
  const next = useRef<HTMLButtonElement>(null)
  const last = slides.length
  const finished = index === last

  function go(target: number) {
    if (target < 0 || target > last) return
    setDirection(target > index ? 'forward' : 'back')
    setIndex(target)
  }

  function close(destination?: OnboardingDestination) {
    markSeen()
    onClose(destination)
  }

  useEffect(() => { next.current?.focus() }, [index])

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') close()
      else if (event.key === 'ArrowRight') go(index + 1)
      else if (event.key === 'ArrowLeft') go(index - 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  const slide = slides[index]
  return <div className="ob-backdrop">
    <section className="ob-dialog" role="dialog" aria-modal="true" aria-labelledby="ob-title">
      <button className="ob-skip" onClick={() => close()} aria-label="Close tour"><X size={17} /></button>
      <div key={index} className={`ob-slide ${direction}`}>
        {finished ? <>
          <div className="ob-art ob-start" aria-hidden><img src={logo} alt="" /></div>
          <div className="ob-text">
            <h2 id="ob-title">Let’s make your first patch</h2>
            <p>Three steps to get going. You can reopen this tour any time from the sidebar.</p>
            <ol className="ob-setup">
              {setup.map(({ step, detail, destination, icon }, i) => <li key={step} style={vars({ '--i': i })}>
                <button onClick={() => close(destination)}>
                  <span className="ob-num">{icon}</span>
                  <span><b>{step}</b><small>{detail}</small></span>
                  <ArrowRight size={15} />
                </button>
              </li>)}
            </ol>
          </div>
        </> : <>
          {slide.art}
          <div className="ob-text">
            <h2 id="ob-title">{slide.title}</h2>
            {slide.body}
          </div>
        </>}
      </div>
      <footer className="ob-footer">
        <div className="ob-dots" role="tablist" aria-label="Tour progress">
          {Array.from({ length: last + 1 }, (_, i) => <button key={i} role="tab" aria-selected={i === index}
            aria-label={`Step ${i + 1} of ${last + 1}`} className={i === index ? 'active' : ''} onClick={() => go(i)} />)}
        </div>
        <div className="ob-actions">
          {index > 0 && <button className="secondary" onClick={() => go(index - 1)}><ArrowLeft size={15} />Back</button>}
          {finished
            ? <button ref={next} className="primary" onClick={() => close()}>Start using Patchwork</button>
            : <button ref={next} className="primary" onClick={() => go(index + 1)}>
              {index === 0 ? 'Show me how' : 'Next'}<ArrowRight size={15} />
            </button>}
        </div>
      </footer>
    </section>
  </div>
}
