import { useEffect, useRef } from 'react'

// Draws the log-Mel spectrogram returned by the backend (rows = Mel bands, low frequencies at the bottom).
export default function Spectrogram({ data }) {
  const canvasRef = useRef(null)

  useEffect(() => {
    if (!data?.length) return
    const canvas = canvasRef.current
    const ctx = canvas.getContext('2d')
    const rows = data.length
    const cols = data[0].length
    canvas.width = cols
    canvas.height = rows

    const flat = data.flat()
    const min = Math.min(...flat)
    const max = Math.max(...flat)
    const img = ctx.createImageData(cols, rows)
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const v = (data[r][c] - min) / (max - min || 1)
        const i = ((rows - 1 - r) * cols + c) * 4
        // Greyscale: darker = more energy
        const shade = Math.round(250 - 230 * v)
        img.data[i] = shade
        img.data[i + 1] = shade
        img.data[i + 2] = shade
        img.data[i + 3] = 255
      }
    }
    ctx.putImageData(img, 0, 0)
  }, [data])

  return (
    <div>
      <canvas ref={canvasRef} className="spectrogram" />
      <div className="spectrogram-axis"><span>0 s</span><span>Time →</span><span>end</span></div>
    </div>
  )
}
