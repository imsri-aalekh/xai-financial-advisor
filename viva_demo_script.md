# Viva Defense & Demo Script

**Student:** Aalekh Srivastava (2024AA05408)
**Topic:** Explainable AI for Financial Advisory

---

## Part 1: Presentation Walkthrough

*The PowerPoint presentation is located at:*
`/Users/aalekhmacbook/Documents/Dissertation/xai-financial-advisor/presentation/Viva_Presentation_Aalekh_May2026.pptx`

### **Slide 1: Title & Introduction**
* "Good morning/afternoon respected evaluators. My name is Aalekh Srivastava, and my M.Tech dissertation is titled 'Explainable AI for Financial Advisory: Building Transparent, Trustworthy AI-Powered Investment Advisory Systems'."
* "Today I'll be sharing the progress made up to the end of Week 3 of my project."

### **Slide 2 & 3: Problem & Motivation**
* "The core problem we're addressing is the **trust deficit** in AI-driven finance. While LLMs are powerful, they are black boxes. In finance, clients and regulators (like the SEC or SEBI) demand to know *why* a decision was made."
* "Our solution combines a ReAct-based LangGraph agent with a multi-layer Explainable AI (XAI) framework."

### **Slide 4 & 5: Objectives & Landscape**
* "The four main objectives are building the agent, implementing self-improvement via Reflexion, adding a 3-layer XAI framework, and building an interactive dashboard."
* "This places our work at the intersection of Agent architectures (ReAct, Reflexion) and XAI (SHAP, DiCE)."

### **Slides 6 to 10: Literature Review**
* **ReAct (Slide 6):** "We use ReAct to force the agent to expose its reasoning in a Thought-Action-Observation loop."
* **Reflexion (Slide 7):** "This enables the agent to evaluate its own plans. If a plan fails, it generates a verbal critique and tries again."
* **XAI (Slide 9):** "This is a key slide. We use a novel 3-layer approach: SHAP for feature attribution (layer 1), DiCE for counterfactuals (layer 2), and a novel application of AgentSHAP to measure which tools the agent relied on most (layer 3)."
* **Data (Slide 10):** "We ground this in real-world data using FAR-Trans for assets and SCF 2022 for client personas."

### **Slide 11 & 12: Research Gap & Methodology**
* "The unique contribution here is applying AgentSHAP to financial advisory and combining it with ReAct and Reflexion."
* "Our methodology implements the 3 XAI layers directly on top of the agent's decision-making pipeline."

### **Slide 13 to 15: Architecture & Structure**
* "Here you can see the LangGraph pipeline: Risk Profiler → Asset Allocator → Retirement Planner → Tax Optimizer."
* "The code is structured modularly in the `src/` directory, separating the agent logic, financial tools, and XAI explainers."

### **Slide 16 & 17: Timeline & Current Progress**
* "We are currently at the end of Week 3. The foundation phase is complete. I've finished the comprehensive literature review, scaffolded the project, and finalized the tech stack."
* "Next week, I will be integrating the FAR-Trans and SCF datasets to build the core agent."

### **Slide 18 & 19: Outcomes & Conclusion**
* "The final deliverable will be a working agent with a Streamlit dashboard that provides multi-layer explanations for every financial recommendation."
* "Thank you. I'd now like to show you a brief demonstration of the agent's current capabilities."

---

## Part 2: Live Demonstration

*Before the demo, make sure you are in the project directory and your virtual environment is activated.*

### **Setup (Run these in your terminal before screen sharing):**
```bash
cd /Users/aalekhmacbook/Documents/Dissertation/xai-financial-advisor
source .venv/bin/activate
```

### **Demo 1: Full Pipeline for a Specific Client**
*Explain to the evaluator: "I will now run the agent for a specific synthetic client persona. You will see the agent's internal reasoning (the ReAct loop) and the final financial plan with a Layer 1 SHAP explanation."*

**Command to run:**
```bash
python demo.py --client CLIENT_001
```

*What to point out during execution:*
1. **The Reasoning Trace:** Show how the agent uses the `RiskProfiler` and `AssetAllocator` tools. Highlight the "Thought" process before each action.
2. **The Final Plan:** Show the generated asset allocation and retirement success probability.
3. **The XAI Output (SHAP):** Point out the text-based SHAP explanation at the end (e.g., "Age had the most significant impact on the risk score...").

### **Demo 2: Batch Processing Summary**
*Explain to the evaluator: "We can also run the agent across all our synthetic client personas to see a summarized view of the generated plans and success rates. I'm using the `--quiet` flag here because printing the full reasoning trace (all the Thoughts/Actions) for every single client would take too long and flood the screen. The `--quiet` flag hides the internal agent chatter so we just get the clean summary table."*

**Command to run:**
```bash
python demo.py --quiet
```

*What to point out during execution:*
1. The summary table showing different clients.
2. How the `Risk` and `Success%` vary based on the different client profiles (e.g., conservative vs. aggressive).

### **Demo 3: Interactive XAI Dashboard (Streamlit)**
*Explain to the evaluator: "Finally, we have an interactive Streamlit dashboard that serves as the frontend for the advisor. This provides a clean UI to interact with the agent and view the SHAP/DiCE explainability visualizations."*

**Command to run:**
```bash
streamlit run src/app/streamlit_app.py
```

*What to point out during execution:*
1. The clean UI where an advisor would input client details.
2. The different tabs for XAI (SHAP Feature Importance, Counterfactual Scenarios).

---
**End of Demo.** "This concludes the progress update. I am happy to take any questions."
