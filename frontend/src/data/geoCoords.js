// ISO3 -> [longitude, latitude] centroids for animated Trade Arcs from Indonesia
export const INDONESIA_COORDS = [113.9, -2.5]

export const ISO3_COORDS = {
  IDN: [113.9, -2.5],
  USA: [-98.5, 39.8],
  CHN: [104.2, 35.8],
  JPN: [138.2, 36.2],
  KOR: [127.8, 36.5],
  SGP: [103.8, 1.35],
  MYS: [102.0, 4.2],
  THA: [101.0, 15.8],
  VNM: [106.2, 16.0],
  PHL: [122.0, 12.8],
  KHM: [104.9, 12.6],
  MMR: [96.0, 21.9],
  LAO: [102.5, 19.8],
  BRN: [114.7, 4.5],
  IND: [78.9, 21.0],
  PAK: [69.3, 30.4],
  BGD: [90.4, 23.7],
  LKA: [80.7, 7.8],
  AUS: [133.8, -25.3],
  NZL: [172.5, -41.5],
  HKG: [114.2, 22.3],
  S19: [121.0, 23.7], // Taiwan / Other Asia nes
  TWN: [121.0, 23.7],
  DEU: [10.4, 51.2],
  NLD: [5.3, 52.1],
  GBR: [-2.5, 54.5],
  FRA: [2.2, 46.6],
  ITA: [12.5, 42.5],
  ESP: [-3.7, 40.4],
  BEL: [4.5, 50.8],
  CHE: [8.2, 46.8],
  AUT: [14.5, 47.5],
  POL: [19.1, 52.0],
  SWE: [16.5, 62.0],
  NOR: [9.5, 61.5],
  DNK: [9.5, 56.2],
  FIN: [26.0, 64.0],
  CZE: [15.5, 49.8],
  HUN: [19.5, 47.2],
  ROU: [25.0, 45.9],
  GRC: [22.0, 39.1],
  PRT: [-8.2, 39.5],
  IRL: [-8.2, 53.4],
  UKR: [31.2, 49.0],
  RUS: [95.0, 61.5],
  SRB: [21.0, 44.0],
  TUR: [35.2, 39.0],
  SAU: [45.0, 24.0],
  ARE: [54.3, 24.3],
  QAT: [51.2, 25.3],
  KWT: [47.5, 29.3],
  OMN: [56.0, 21.5],
  JOR: [36.5, 31.2],
  ISR: [34.8, 31.4],
  IRQ: [43.7, 33.2],
  IRN: [53.7, 32.4],
  EGY: [30.8, 26.8],
  MAR: [-7.1, 31.8],
  DZA: [2.6, 28.0],
  TUN: [9.5, 34.0],
  ZAF: [24.0, -29.0],
  NGA: [8.7, 9.1],
  KEN: [37.9, 0.2],
  GHA: [-1.0, 7.9],
  SEN: [-14.5, 14.5],
  CIV: [-5.5, 7.5],
  ETH: [39.6, 9.1],
  TZA: [34.9, -6.4],
  CAN: [-106.3, 56.1],
  MEX: [-102.5, 23.6],
  BRA: [-51.9, -14.2],
  ARG: [-63.6, -38.4],
  CHL: [-71.5, -35.6],
  COL: [-74.3, 4.6],
  PER: [-75.0, -9.2],
  ECU: [-78.2, -1.8],
  PAN: [-80.8, 8.5],
  DOM: [-70.2, 18.7],
  KAZ: [66.9, 48.0],
  UZB: [64.6, 41.4],
  GEO: [43.4, 42.3],
  AZE: [47.6, 40.1],
  LBN: [35.8, 33.9],
  YEM: [48.5, 15.6],
  PNG: [143.9, -6.3],
}

// BACI country_code (UN M49 variant) -> world-atlas ISO 3166-1 numeric 3-digit string
const BACI_TO_ATLAS_NUM = {
  842: '840', // USA
  251: '250', // France
  381: '380', // Italy
  579: '578', // Norway
  699: '356', // India
  757: '756', // Switzerland
  490: '158', // Taiwan / Other Asia nes
  58: '056',  // Belgium
  711: '710', // South Africa
  528: '528', // Netherlands
}

export function baciCodeToAtlasId(code) {
  if (code == null) return null
  const n = Number(code)
  if (BACI_TO_ATLAS_NUM[n]) return BACI_TO_ATLAS_NUM[n]
  return String(n).padStart(3, '0')
}
