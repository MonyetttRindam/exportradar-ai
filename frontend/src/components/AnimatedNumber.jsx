import React, { useEffect, useRef, useState } from 'react'
import { animate } from 'framer-motion'

export default function AnimatedNumber({ value, formatter = (v) => v.toFixed(0), duration = 0.75, className = '' }) {
  const [display, setDisplay] = useState(() => formatter(Number(value) || 0))
  const prevRef = useRef(Number(value) || 0)

  useEffect(() => {
    const target = Number(value) || 0
    const start = prevRef.current
    prevRef.current = target
    const controls = animate(start, target, {
      duration,
      ease: [0.22, 1, 0.36, 1],
      onUpdate: (latest) => setDisplay(formatter(latest)),
    })
    return () => controls.stop()
  }, [value, duration])

  return <span className={`font-mono-num ${className}`}>{display}</span>
}
