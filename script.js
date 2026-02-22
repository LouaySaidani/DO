document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('predictionForm');
    const predictBtn = document.getElementById('predictBtn');
    const resultDashboard = document.getElementById('resultDashboard');
    const welcomePlaceholder = document.getElementById('welcomePlaceholder');

    // UI Result Elements
    const resName = document.getElementById('resName');
    const resDesc = document.getElementById('resDesc');
    const resIcon = document.getElementById('resIcon');
    const resInsight = document.getElementById('resInsight');
    const resRisk = document.getElementById('resRisk');
    const confidenceBadge = document.getElementById('confidenceBadge');

    let shapChart = null;

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        // State: Premium Loading
        predictBtn.classList.add('loading');
        predictBtn.disabled = true;

        // Basic delay to let the animation play and feel "computational"
        const startTime = Date.now();

        const formData = new FormData(form);
        const payload = Object.fromEntries(formData.entries());

        // Clean numeric types for API
        const numericFields = [
            'Age', 'Estimated_Annual_Income', 'Adult_Dependents', 'Child_Dependents',
            'Infant_Dependents', 'Vehicles_on_Policy', 'Previous_Claims_Filed',
            'Policy_Cancelled_Post_Purchase', 'Custom_Riders_Requested',
            'Underwriting_Processing_Days', 'Days_Since_Quote',
            'Previous_Policy_Duration_Months'
        ];

        numericFields.forEach(field => {
            if (payload[field]) payload[field] = parseFloat(payload[field]);
        });

        try {
            const response = await fetch('http://localhost:8000/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || 'Erreur Serveur');
            }

            const data = await response.json();

            // Ensure حداقل 1.2s of loading for "experience"
            const elapsed = Date.now() - startTime;
            if (elapsed < 1200) {
                await new Promise(r => setTimeout(r, 1200 - elapsed));
            }

            // 1. Fill Result Content
            resName.textContent = data.recommendation.name;
            resDesc.textContent = data.recommendation.desc;
            resIcon.textContent = data.recommendation.icon;
            resInsight.textContent = data.insight;
            resRisk.textContent = data.raw_stats.risk_score;
            confidenceBadge.textContent = data.confidence + '% Match';

            // 2. Animate Result Display
            welcomePlaceholder.classList.add('hidden-ui');
            resultDashboard.style.display = 'flex';
            resultDashboard.classList.add('fade-in');

            // 3. Render Dashboard Charts
            renderShapChart(data.explanation);

        } catch (error) {
            console.error('Core Error:', error);
            alert(`⚠️ Erreur: ${error.message}\n\nVérifiez que le terminal 'app.py' est bien lancé.`);
        } finally {
            predictBtn.classList.remove('loading');
            predictBtn.disabled = false;
        }
    });

    function renderShapChart(explanations) {
        const ctx = document.getElementById('shapChart').getContext('2d');

        const labels = explanations.map(e => e.feature);
        const values = explanations.map(e => e.impact);
        const colors = values.map(v => v > 0 ? '#6366f1' : '#f43f5e'); // Indigo (+) vs Rose (-)

        if (shapChart) {
            shapChart.destroy();
        }

        shapChart = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [{
                    label: 'Impact Décisionnel (SHAP)',
                    data: values,
                    backgroundColor: colors,
                    borderRadius: 10,
                    barThickness: 24
                }]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                animation: {
                    duration: 2000,
                    easing: 'easeOutElastic'
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        enabled: true,
                        backgroundColor: '#0b1120',
                        padding: 12,
                        titleFont: { size: 14, weight: 'bold' },
                        bodyFont: { size: 13 },
                        displayColors: false
                    }
                },
                scales: {
                    x: {
                        grid: { color: 'rgba(255,255,255,0.03)' },
                        ticks: { color: '#94a3b8' }
                    },
                    y: {
                        grid: { display: false },
                        ticks: { color: '#f8fafc', font: { weight: '600', size: 12 } }
                    }
                }
            }
        });
    }
});
