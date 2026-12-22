#set page(paper: "a4", margin: (x: 16mm, y: 15mm))
#set text(font: "DejaVu Sans", size: 9pt, fill: rgb("#1a202c"))

#let dark = rgb("#7f1d1d")
#let accent = rgb("#b91c1c")
#let bg = rgb("#fef2f2")
#let line = rgb("#fecaca")

#rect(width: 100%, fill: dark, inset: (x: 14pt, y: 11pt), radius: 3pt)[
  #text(fill: white, size: 14pt, weight: "bold")[DC-3590-ERR — Faulty Test Datasheet (Intentional Error Fixture)] \
  #text(fill: rgb("#fecaca"), size: 8.5pt)[Contains intentional 10x decimal error on Torque constant & mismatched Mechanical time constant]
]

#v(10pt)

#table(
  columns: (58%, 22%, 20%),
  stroke: (x: none, y: 0.4pt + line),
  fill: (_, y) => if calc.odd(y) { bg } else { white },
  inset: (x: 8pt, y: 5pt),
  align: (left, right, left),
  [*Parameter*], [*Value*], [*Unit*],
  "Nominal voltage", "24.0", "V",
  "No load speed", "7030", "rpm",
  "No load current", "137", "mA",
  "Nominal speed", "6510", "rpm",
  "Nominal torque", "95.0", "mNm",
  "Nominal current", "3.06", "A",
  "Stall torque", "1277", "mNm",
  "Stall current", "39.3", "A",
  "Max. efficiency", "88.5", "%",
  "Terminal resistance", "0.611", "Ohm",
  "Terminal inductance", "0.119", "mH",
  "Torque constant", "3.25", "mNm/A",
  "Speed constant", "294", "rpm/V",
  "Speed/torque gradient", "5.51", "rpm/mNm",
  "Mechanical time constant", "18.5", "ms",
  "Rotor inertia", "65.6", "g·cm²",
)
