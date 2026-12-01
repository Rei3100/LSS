export const unknown = '未確認'

export function duration(ms: number | null): string {
  if (ms === null) return '—'
  const seconds = Math.floor(ms / 1000)
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0')
}

export function audioFormat({ codec, bitDepth, sampleRate }: {
  codec: string | null
  bitDepth: number | null
  sampleRate: number | null
}): string {
  if (!codec) return '—'
  const name = codec.toUpperCase().replace(/^PCM_.*/, 'PCM')
  if (sampleRate === null) return name
  return name + ' ' + (bitDepth === null ? '' : bitDepth + '/') +
    sampleRate / 1000 + (bitDepth === null ? ' kHz' : '')
}
