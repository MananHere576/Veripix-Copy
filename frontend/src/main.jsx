import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, Routes, Route } from 'react-router-dom'

import LandingPage from './LandingPage.jsx'
import App from './App.jsx' 

import './index.css' 

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        {/* The Front Door */}
        <Route path="/" element={<LandingPage />} />
        
        {/* Your Main Dashboard */}
        <Route path="/tool" element={<App />} />
      </Routes>
    </BrowserRouter>
  </React.StrictMode>,
)