import product from '../../../product.json'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import './styles.css'

document.title = product.displayName

createRoot(document.getElementById('root')!).render(<App />)
