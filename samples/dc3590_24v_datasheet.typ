#set page(paper: "a4", margin: (x: 16mm, y: 15mm))
#set text(font: "DejaVu Sans", size: 9pt, fill: rgb("#1a202c"))

#let navy = rgb("#0f2b46")
#let accent = rgb("#1b6ca8")
#let bg = rgb("#f4f7fa")
#let line = rgb("#cbd5e1")

// Header Banner
#rect(width: 100%, fill: navy, inset: (x: 14pt, y: 11pt), radius: 3pt)[
  #grid(
    columns: (1fr, auto),
    align: (left, right),
    [
      #text(fill: white, size: 15pt, weight: "bold")[DC-3590-24V — Ø35 mm, Graphite Brushes, 90 W] \
      #text(fill: rgb("#cbd5e1"), size: 9pt)[Permanent-Magnet Brushed DC Precision Drive | Technical Datasheet]
    ],
    [
      #text(fill: rgb("#93c5fd"), size: 8.5pt, weight: "bold")[Part No. AD-3590-24-GB] \
      #text(fill: rgb("#cbd5e1"), size: 8pt)[Doc. Rev. 2.4 | 2026-12]
    ]
  )
]

#v(8pt)
#text(size: 8.8pt, fill: rgb("#334155"))[
  Ironless core winding permanent-magnet DC motor engineered for high dynamic response, low rotor inertia, and linear speed-torque characteristics in industrial servo, robotics, and medical automation axes.
]

#v(8pt)

#let spec-table(title, rows) = {
  block(breakable: false)[
    #rect(width: 100%, fill: accent, inset: (x: 8pt, y: 5pt), radius: (top: 2pt))[
      #text(fill: white, weight: "bold", size: 9.2pt)[#title]
    ]
    #table(
      columns: (58%, 22%, 20%),
      stroke: (x: none, y: 0.4pt + line),
      fill: (_, y) => if calc.odd(y) { bg } else { white },
      inset: (x: 8pt, y: 4.5pt),
      align: (left, right, left),
      [*Parameter*], [*Value*], [*Unit*],
      ..rows.flatten()
    )
  ]
}

#spec-table("1. Values at Nominal Voltage (25 °C Ambient)", (
  ("Nominal voltage", "24.0", "V"),
  ("No load speed", "7030", "rpm"),
  ("No load current", "137", "mA"),
  ("Nominal speed", "6510", "rpm"),
  ("Nominal torque (max. continuous torque)", "95.0", "mNm"),
  ("Nominal current (max. continuous current)", "3.06", "A"),
  ("Stall torque", "1277", "mNm"),
  ("Stall current", "39.3", "A"),
  ("Max. efficiency", "88.5", "%"),
))

#v(8pt)

#spec-table("2. Motor Characteristics", (
  ("Terminal resistance", "0.611", "Ohm"),
  ("Terminal inductance", "0.119", "mH"),
  ("Torque constant", "32.5", "mNm/A"),
  ("Speed constant", "294", "rpm/V"),
  ("Speed/torque gradient", "5.51", "rpm/mNm"),
  ("Mechanical time constant", "3.80", "ms"),
  ("Rotor inertia", "65.6", "g·cm²"),
))

#pagebreak()

#rect(width: 100%, fill: navy, inset: (x: 12pt, y: 8pt), radius: 3pt)[
  #text(fill: white, size: 11pt, weight: "bold")[DC-3590-24V — Thermal & Mechanical Specifications (Page 2)]
]

#v(8pt)

#spec-table("3. Thermal Data", (
  ("Thermal resistance housing-ambient", "6.0", "K/W"),
  ("Thermal resistance winding-housing", "1.9", "K/W"),
  ("Thermal time constant winding", "28.4", "s"),
  ("Max. winding temperature", "100", "°C"),
  ("Ambient temperature range", "-30 ... +100", "°C"),
))

#v(8pt)

#spec-table("4. Mechanical Data", (
  ("Max. permissible speed", "12000", "rpm"),
  ("Motor weight", "340", "g"),
  ("Outer diameter", "35.0", "mm"),
  ("Shaft diameter", "6.0", "mm"),
  ("Number of pole pairs", "1", "-"),
))

#v(10pt)
#rect(width: 100%, fill: bg, stroke: 0.5pt + line, inset: 10pt, radius: 3pt)[
  *Engineering Notes & Reference Equations:* \
  All electrical and electromechanical parameters are measured at 25 °C winding temperature with sinusoidal-free DC supply. Nominal torque represents continuous duty at 25 °C ambient without additional heat sink. Short-term peak currents up to stall current are permissible only within thermal duty limits.
]
