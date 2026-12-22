#set page(paper: "a4", margin: (x: 16mm, y: 15mm))
#set text(font: "DejaVu Sans", size: 9pt, fill: rgb("#1a202c"))

#let navy = rgb("#0f2b46")
#let accent = rgb("#1b6ca8")
#let bg = rgb("#f4f7fa")
#let line = rgb("#cbd5e1")

#rect(width: 100%, fill: navy, inset: (x: 14pt, y: 11pt), radius: 3pt)[
  #grid(
    columns: (1fr, auto),
    align: (left, right),
    [
      #text(fill: white, size: 14.5pt, weight: "bold")[RLC-24V-LC10 — Industrial DC-Link EMI Filter Stage] \
      #text(fill: rgb("#cbd5e1"), size: 8.8pt)[2nd-Order Series RLC Low-Pass Network | Technical Datasheet]
    ],
    [
      #text(fill: rgb("#93c5fd"), size: 8.5pt, weight: "bold")[Part No. PF-RLC-24-10M47U] \
      #text(fill: rgb("#cbd5e1"), size: 8pt)[Rev. 1.2 | 2026-12]
    ]
  )
]

#v(10pt)
#rect(width: 100%, fill: accent, inset: (x: 8pt, y: 5pt), radius: (top: 2pt))[
  #text(fill: white, weight: "bold", size: 9.2pt)[Electrical & Dynamic Filter Specifications (25 °C)]
]
#table(
  columns: (58%, 22%, 20%),
  stroke: (x: none, y: 0.4pt + line),
  fill: (_, y) => if calc.odd(y) { bg } else { white },
  inset: (x: 8pt, y: 5pt),
  align: (left, right, left),
  [*Parameter*], [*Value*], [*Unit*],
  "Nominal input voltage", "24.0", "V",
  "Series resistance (total ESR + damping)", "4.70", "Ohm",
  "Series inductance", "10.0", "mH",
  "Shunt capacitance", "47.0", "µF",
  "Natural resonant frequency", "232.2", "Hz",
  "Characteristic impedance", "14.59", "Ohm",
  "Damping ratio", "0.161", "-",
  "Quality factor", "3.10", "-",
  "Resonant bandwidth", "74.8", "Hz",
  "Step overshoot", "59.9", "%",
)
