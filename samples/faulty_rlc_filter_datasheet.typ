#set page(paper: "a4", margin: (x: 16mm, y: 15mm))
#set text(font: "DejaVu Sans", size: 9pt, fill: rgb("#1a202c"))

#let dark = rgb("#7f1d1d")
#let bg = rgb("#fef2f2")
#let line = rgb("#fecaca")

#rect(width: 100%, fill: dark, inset: (x: 14pt, y: 11pt), radius: 3pt)[
  #text(fill: white, size: 14pt, weight: "bold")[RLC-24V-ERR — Faulty Filter Datasheet (nF/µF Prefix Trap)] \
  #text(fill: rgb("#fecaca"), size: 8.5pt)[Contains intentional 1000x capacitance prefix error: 47.0 nF instead of 47.0 µF]
]

#v(10pt)
#table(
  columns: (58%, 22%, 20%),
  stroke: (x: none, y: 0.4pt + line),
  fill: (_, y) => if calc.odd(y) { bg } else { white },
  inset: (x: 8pt, y: 5pt),
  align: (left, right, left),
  [*Parameter*], [*Value*], [*Unit*],
  "Nominal input voltage", "24.0", "V",
  "Series resistance", "4.70", "Ohm",
  "Series inductance", "10.0", "mH",
  "Shunt capacitance", "47.0", "nF",
  "Natural resonant frequency", "232.2", "Hz",
  "Characteristic impedance", "14.59", "Ohm",
  "Damping ratio", "0.161", "-",
  "Quality factor", "3.10", "-",
  "Resonant bandwidth", "74.8", "Hz",
)
