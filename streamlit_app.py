"""
The Sentinel - Streamlit Frontend Application

Multi-Agent Clinical Decision Support System with Safety Validation
Interactive UI for medical query resolution with evidence-based reasoning
"""

import streamlit as st
import sys
import os
import json
from datetime import datetime
from typing import Dict, List

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from agents.orchestrator import SentinelGraph

# ============================================================
# PAGE CONFIG & STYLING
# ============================================================

st.set_page_config(
    page_title="Sentinel - Clinical Decision Support",
    page_icon="S",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Professional Dark UI
st.markdown("""
    <style>
    /* Global Font Settings */
    html, body, [class*="css"] {
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Headers */
    .main-header {
        font-size: 2.2rem;
        font-weight: 600;
        color: #E0E0E0;
        margin-bottom: 5px;
        letter-spacing: 0.5px;
    }
    .subtitle {
        font-size: 1.1rem;
        color: #A0A0A0;
        margin-bottom: 25px;
        font-weight: 300;
    }
    
    /* Section Headers */
    h1, h2, h3 {
        color: #E0E0E0 !important;
        font-weight: 500 !important;
    }
    
    /* Status Boxes */
    .status-box {
        padding: 16px;
        border-radius: 4px;
        margin: 12px 0;
        border-left: 4px solid;
        background-color: #1E1E1E;
    }
    
    .status-success {
        border-color: #00C853;
        background-color: #1b2e21;
    }
    
    .status-warning {
        border-color: #FFAB00;
        background-color: #332b12;
    }
    
    .status-danger {
        border-color: #D50000;
        background-color: #2c1515;
    }
    
    .status-info {
        border-color: #2962FF;
        background-color: #1a2333;
    }

    /* Cards */
    .card {
        background-color: #1E1E1E;
        padding: 20px;
        border-radius: 6px;
        border: 1px solid #333;
        margin-bottom: 15px;
    }
    
    .metric-value {
        font-size: 1.8rem;
        font-weight: 600;
        color: #E0E0E0;
    }
    
    .metric-label {
        font-size: 0.9rem;
        color: #A0A0A0;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 4px;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        padding: 0.5rem 1rem;
    }
    
    /* Source Box */
    .source-box {
        border-left: 3px solid #2962FF;
        padding-left: 15px;
        margin: 10px 0;
    }
    </style>
""", unsafe_allow_html=True)

# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

if "sentinel" not in st.session_state:
    try:
        records_path = "src/data/records/patients.json"
        if not os.path.exists(records_path):
            st.error(f"Patient records not found at {records_path}")
            st.info("Please run: `python src/data/generation.py` to generate synthetic data")
            st.stop()
        
        with st.spinner("Initializing Sentinel System..."):
            st.session_state.sentinel = SentinelGraph(records_path)
            st.session_state.initialized = True
    except Exception as e:
        st.error(f"Failed to initialize Sentinel: {str(e)}")
        st.stop()

if "query_history" not in st.session_state:
    st.session_state.query_history = []

if "current_result" not in st.session_state:
    st.session_state.current_result = None

# ============================================================
# SIDEBAR - CONFIGURATION & HISTORY
# ============================================================

with st.sidebar:
    st.markdown("### Configuration")
    
    st.markdown("""
    <div class="card">
    <small style="color: #A0A0A0;">SYSTEM STATUS</small><br>
    <span style="color: #00C853;">● ONLINE</span>
    <br><br>
    <small style="color: #A0A0A0;">BACKEND</small><br>
    Multi-Agent Graph
    <br><br>
    <small style="color: #A0A0A0;">VALIDATION</small><br>
    Active
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    st.markdown("### Recent Queries")
    if st.session_state.query_history:
        for i, query in enumerate(st.session_state.query_history[-5:], 1):
            if st.button(f"{i}. {query[:50]}...", key=f"history_{i}", use_container_width=True):
                st.session_state.current_query = query
                # No rerun here to avoid refresh loops, just update state
    else:
        st.caption("No queries recorded.")
    
    st.divider()
    
    if st.button("Clear History", use_container_width=True):
        st.session_state.query_history = []
        st.rerun()

# ============================================================
# MAIN CONTENT
# ============================================================

# Header
col1, col2 = st.columns([3, 1])
with col1:
    st.markdown('<div class="main-header">THE SENTINEL</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Autonomous Clinical Quality Audit & Decision Support</div>', unsafe_allow_html=True)

with col2:
    st.markdown(f"""
    <div style="text-align: right; color: #A0A0A0;">
    {datetime.now().strftime('%d %b %Y')}<br>
    {datetime.now().strftime('%H:%M:%S')}
    </div>
    """, unsafe_allow_html=True)

st.write("") # Spacer

# ============================================================
# QUERY INPUT SECTION
# ============================================================

container = st.container()
with container:
    st.markdown("### Clinical Inquiry")
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        user_query = st.text_area(
            "Query Parameters",
            label_visibility="collapsed",
            placeholder="Enter clinical query for analysis... (e.g., Treatment protocols for elderly T2DM patients with hypertension)",
            height=120
        )
    
    with col2:
        st.markdown("""
        <div style="font-size: 0.85rem; color: #A0A0A0; padding: 10px; border: 1px solid #333; border-radius: 4px;">
        <strong>System Capabilities</strong><br>
        • Practice Guidelines<br>
        • Interaction Checks<br>
        • Protocol Validation<br>
        • Safety Analysis
        </div>
        """, unsafe_allow_html=True)

# ============================================================
# QUERY EXECUTION
# ============================================================

if st.button("INITIATE ANALYSIS", type="primary"):
    if not user_query or not user_query.strip():
        st.error("Please provide a valid clinical query.")
    else:
        # Add to history
        if user_query not in st.session_state.query_history:
            st.session_state.query_history.append(user_query)
        
        # Execute query through the system
        with st.status("Processing Clinical Data...", expanded=True) as status:
            try:
                st.write("Route: Analyzing Query Intent...")
                # Run through orchestrator
                result = st.session_state.sentinel.process_query(user_query)
                
                st.write("Context: Retrieving Patient Data...")
                st.write("Agents: synthesizing Response...")
                st.write("Safety: Verifying Clinical Validity...")
                
                st.session_state.current_result = result
                status.update(label="Analysis Complete", state="complete", expanded=False)
                
            except Exception as e:
                status.update(label="Analysis Failed", state="error")
                st.error(f"System Error: {str(e)}")

# ============================================================
# RESULTS DISPLAY
# ============================================================

if st.session_state.current_result:
    result = st.session_state.current_result
    
    st.divider()
    
    # KPI / Metrics Bar
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        conf = result.get("confidence", 0)
        color = "#00C853" if conf > 0.8 else "#FFAB00" if conf > 0.6 else "#D50000"
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Confidence</div>
            <div class="metric-value" style="color: {color}">{conf:.1%}</div>
        </div>
        """, unsafe_allow_html=True)
        
    with col2:
        sources = len(result.get("sources", []))
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Evidence Points</div>
            <div class="metric-value">{sources}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        verified = result.get("verified", False)
        status_text = "VERIFIED" if verified else "UNVERIFIED"
        color = "#00C853" if verified else "#FFAB00"
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Verification</div>
            <div class="metric-value" style="color: {color}">{status_text}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        hallucination = result.get("hallucination_detected", False)
        status_text = "DETECTED" if hallucination else "CLEAN"
        color = "#D50000" if hallucination else "#00C853"
        st.markdown(f"""
        <div class="card">
            <div class="metric-label">Hallucination</div>
            <div class="metric-value" style="color: {color}">{status_text}</div>
        </div>
        """, unsafe_allow_html=True)

    # Detailed Results
    st.markdown("### Clinical Assessment")
    
    tab1, tab2, tab3, tab4 = st.tabs(
        ["Clinical Reasoning", "Evidence Basis", "Safety & Compliance", "System Diagnostics"]
    )
    
    with tab1:
        if "answer" in result and result["answer"]: # Check if answer is not empty
            # Use specific class for styling if needed, but rely on native markdown for rendering
            st.markdown(f"""<div style="padding: 10px; border-left: 4px solid #00BCD4; background-color: #262730; margin-bottom: 20px;">
            <span style="color: #E0E0E0; font-weight: 600;">GENERATED CLINICAL RESPONSE</span>
            </div>""", unsafe_allow_html=True)
            
            st.markdown(result['answer'])
        else:
            st.info("No definitive answer could be generated based on current evidence.")
    
    with tab2:
        if "sources" in result and result["sources"]:
            for i, source in enumerate(result["sources"], 1):
                # Ensure we have a valid dictionary even if source is string (fallback)
                if isinstance(source, str):
                    content = source
                    meta_info = "Source Text"
                else:
                    content = source.get("clinical_note", source.get("page_content", "No content available"))
                    score = source.get('rrf_score', source.get('score', 0))
                    score_display = f"{score:.4f}" if score < 0.01 else f"{score:.2f}"
                    meta_info = f"Ref ID: {source.get('patient_id', 'Unknown')[:8]} | Score: {score_display}"

                with st.expander(f"Reference {i}: {meta_info}"):
                    st.markdown(f"""
                    <div class="source-box" style="color: #D0D0D0; background-color: #1E1E1E; padding: 10px; border-radius: 4px;">
                    {content}
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.warning("No supporting clinical evidence retrieved.")
    
    with tab3:
        # Confidence Analysis
        if "confidence" in result:
            conf = result["confidence"]
            cls = "status-success" if conf >= 0.8 else "status-warning" if conf >= 0.6 else "status-danger"
            label = "High Confidence" if conf >= 0.8 else "Medium Confidence" if conf >= 0.6 else "Low Confidence"
            
            st.markdown(f"""
            <div class="status-box {cls}">
            <strong>Confidence Assessment:</strong> {label} ({conf:.0%})
            </div>""", unsafe_allow_html=True)
        
        # Hallucination Check
        if "hallucination_detected" in result:
            if result["hallucination_detected"]:
                st.markdown("""
                <div class="status-box status-danger">
                <strong>Clinical Guard Alert:</strong> The generated response contains potential clinical safety issues. Review the alerts below.
                </div>""", unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="status-box status-success">
                <strong>Clinical Guard:</strong> No clinical safety issues detected. Response is clinically sound.
                </div>""", unsafe_allow_html=True)
        
        # Detected Safety Issues (from Clinical Guard)
        if "safety_issues" in result and result["safety_issues"]:
            for issue in result["safety_issues"]:
                st.markdown(f"""
                <div class="status-box status-danger">
                <strong>Alert:</strong> {issue}
                </div>""", unsafe_allow_html=True)
        
        # Clinical Guard metadata
        guard_meta = result.get("metadata", {}).get("clinical_guard", {})
        if guard_meta:
            drugs = guard_meta.get("drugs_detected", [])
            if drugs:
                st.markdown(f"""
                <div class="status-box status-info">
                <strong>Drugs Detected in Response:</strong> {', '.join(d.title() for d in drugs)}
                </div>""", unsafe_allow_html=True)
    
    with tab4:
        debug_info = {
            "query_intent": result.get("query", ""),
            "routing_path": result.get("metadata", {}).get("route", "unknown"),
            "complexity_score": result.get("metadata", {}).get("complexity", 0),
            "verification_status": result.get("verified", False),
            "evidence_count": len(result.get("sources", [])),
            "clinical_guard": result.get("metadata", {}).get("clinical_guard", {}),
            "quality_score": result.get("metadata", {}).get("quality_score", "N/A"),
        }
        st.json(debug_info)
        
        if "execution_path" in result:
            st.markdown("**Execution Trace:**")
            for i, step in enumerate(result["execution_path"], 1):
                st.text(f"{i:02d} > {step}")

# ============================================================
# FOOTER
# ============================================================

st.write("")
st.write("")
st.markdown("""
<div style="border-top: 1px solid #333; padding-top: 20px; color: #666; font-size: 0.8rem; text-align: center;">
THE SENTINEL SYSTEM | Clinical Quality Audit v1.0.0
<br>
Note: This system relies on probabilistic models. Always verify with standard protocols.
</div>
""", unsafe_allow_html=True)
