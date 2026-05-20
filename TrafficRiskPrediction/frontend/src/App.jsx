import React, { useState, useRef } from 'react';
import axios from 'axios';
import { Camera, AlertTriangle, Car, Activity, Upload, CheckCircle2, Video } from 'lucide-react';
import './App.css';

function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
      setResult(null);
      setError(null);
    }
  };

  const simulateTraffic = () => {
    setFile(null);
    if(fileInputRef.current) fileInputRef.current.value = "";
    
    // Simulate high density or random
    const randCount = Math.floor(Math.random() * 40) + 5;
    const randSpeed = Math.floor(Math.random() * 100) + 10;
    
    analyzeRequest(null, { vehicle_count: randCount, average_speed: randSpeed });
  };

  const analyzeVideo = () => {
    if (!file) {
      setError("Please select a video file or use simulation.");
      return;
    }
    analyzeRequest(file, null);
  };

  const analyzeRequest = async (videoFile, simulationData) => {
    setLoading(true);
    setError(null);
    setResult(null);
    
    try {
      let data, headers;
      
      if (videoFile) {
        data = new FormData();
        data.append('video', videoFile);
        headers = { 'Content-Type': 'multipart/form-data' };
      } else if (simulationData) {
        data = simulationData;
        headers = { 'Content-Type': 'application/json' };
      }

      const response = await axios.post('http://localhost:5000/predict-risk', data, { headers });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError(err.response?.data?.error || "Failed to connect to the server.");
    } finally {
      setLoading(false);
    }
  };

  const getRiskColor = (level) => {
    switch(level) {
      case 'LOW': return 'var(--color-success)';
      case 'MEDIUM': return 'var(--color-warning)';
      case 'HIGH': return 'var(--color-danger)';
      default: return 'var(--text-secondary)';
    }
  };

  return (
    <div className="app-container">
      <header className="header glass-panel">
        <Camera size={32} className="header-icon" color="var(--color-accent)"/>
        <h1 className="gradient-text">Traffic Risk Analytics AI</h1>
      </header>

      <main className="main-content">
        <section className="input-section glass-panel">
          <h2>Input Source</h2>
          <div className="upload-area" onClick={() => fileInputRef.current?.click()}>
            <Upload size={48} color="var(--text-secondary)" />
            <p>{file ? file.name : "Click to Upload Traffic Video"}</p>
            <input 
              type="file" 
              accept="video/*" 
              ref={fileInputRef} 
              style={{display: 'none'}} 
              onChange={handleFileChange} 
            />
          </div>
          
          <div className="actions">
            <button className="primary-btn" onClick={analyzeVideo} disabled={!file || loading}>
              {loading && file ? "Analyzing..." : "Analyze Video"}
            </button>
            <div className="divider">OR</div>
            <button className="secondary-btn" onClick={simulateTraffic} disabled={loading}>
              {loading && !file ? "Simulating..." : "Simulate Traffic"}
            </button>
          </div>
          
          {error && <div className="error-message">{error}</div>}
        </section>

        {result && (
          <section className="dashboard-section glass-panel">
            <div className="dashboard-header">
              <h2>Analysis Results</h2>
              <span className="source-badge">Live Source: {result.source}</span>
            </div>

            {result.risk_level === 'HIGH' && (
              <div className="alert-banner">
                <AlertTriangle size={24} />
                <span>⚠ High Accident Risk Detected ⚠</span>
              </div>
            )}

            <div className="metrics-grid">
              <div className="metric-card">
                <div className="metric-icon-wrap" style={{background: 'rgba(59, 130, 246, 0.1)'}}>
                  <Car size={28} color="var(--color-accent)"/>
                </div>
                <div className="metric-data">
                  <span className="metric-value">{result.vehicle_count}</span>
                  <span className="metric-label">Vehicles Detected</span>
                </div>
              </div>

              <div className="metric-card">
                <div className="metric-icon-wrap" style={{background: 'rgba(168, 85, 247, 0.1)'}}>
                  <Activity size={28} color="#a855f7"/>
                </div>
                <div className="metric-data">
                  <span className="metric-value">{result.average_speed} <small>km/h</small></span>
                  <span className="metric-label">Avg. Speed</span>
                </div>
              </div>

              <div className="metric-card risk-card" style={{borderColor: getRiskColor(result.risk_level)}}>
                <div className="metric-icon-wrap" style={{background: `${getRiskColor(result.risk_level)}20`}}>
                  {result.risk_level === 'LOW' ? <CheckCircle2 size={28} color={getRiskColor(result.risk_level)} /> : 
                   result.risk_level === 'MEDIUM' ? <Activity size={28} color={getRiskColor(result.risk_level)} /> :
                   <AlertTriangle size={28} color={getRiskColor(result.risk_level)} />}
                </div>
                <div className="metric-data">
                  <span className="metric-value" style={{color: getRiskColor(result.risk_level)}}>
                    {result.risk_level}
                  </span>
                  <span className="metric-label">Risk Level ({result.confidence}%)</span>
                </div>
              </div>
            </div>
            
            <div className="chart-placeholder">
               {/* A simple visual representing data processing */}
               <div className="status-indicator">
                 <div className="pulse-dot" style={{backgroundColor: getRiskColor(result.risk_level)}}></div>
                 <span>System actively monitoring conditions</span>
               </div>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

export default App;
