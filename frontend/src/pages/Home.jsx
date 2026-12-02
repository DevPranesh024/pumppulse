import { Link } from 'react-router-dom'
import { useAuth } from '../AuthContext.jsx'

const steps = [
  ['01', 'Record', 'Record 10 seconds of your pump running with any microphone and save it as a WAV file.'],
  ['02', 'Upload', 'Choose the pump and upload the recording on the Analyse page.'],
  ['03', 'Analyse', 'A CNN trained on real pump recordings converts the sound to a Mel spectrogram and checks it.'],
  ['04', 'Act', 'Abnormal results create a maintenance alert so your team can inspect the pump early.'],
]

export default function Home() {
  const { user } = useAuth()
  return (
    <>
      <section className="hero">
        <h1>Hear pump problems <span className="accent">before</span> they become breakdowns.</h1>
        <p className="lead">
          PumpPulse uses deep learning to analyse water pump sounds and flag abnormal behaviour,
          helping hostels, apartments, hospitals and small industries plan maintenance instead of reacting to failures.
        </p>
        <div className="row">
          <Link to={user ? '/upload' : '/register'} className="btn btn-primary btn-lg">
            {user ? 'Analyse a recording' : 'Get started'}
          </Link>
          {!user && <Link to="/login" className="btn btn-ghost btn-lg">Log in</Link>}
        </div>
      </section>

      <section>
        <h2>How it works</h2>
        <div className="grid grid-4">
          {steps.map(([num, title, text]) => (
            <div className="card" key={title}>
              <div className="step-num">{num}</div>
              <h3>{title}</h3>
              <p className="muted">{text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <h2>About the model</h2>
        <p>
          The classifier is a convolutional neural network (CNN) trained on the pump recordings of the public
          MIMII dataset (Hitachi, Ltd., CC BY-SA 4.0), which contains normal and faulty pump sounds recorded in
          real factory noise. Each recording is converted to a log-Mel spectrogram, an image of how the sound's
          frequencies change over time, which the CNN classifies as <b>normal</b> or <b>abnormal</b>.
        </p>
        <p className="muted">
          PumpPulse is a decision-support tool: an abnormal result means "inspect this pump", not a confirmed diagnosis.
        </p>
      </section>
    </>
  )
}
