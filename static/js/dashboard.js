/* ==========================================================================
   InstaShield AI - Model Metrics Chart.js Dashboard Visualizer
   ========================================================================== */

let rocChartInstance = null;
let featureChartInstance = null;

async function renderDashboardCharts() {
    try {
        const response = await fetch('/api/metrics');
        const res = await response.json();
        if (!res.success) return;

        const metrics = res.metrics;

        // 1. Render ROC Curve Chart
        renderROCChart(metrics.roc_curve);

        // 2. Render Feature Importances Bar Chart
        renderFeatureImportanceChart(metrics.feature_importances);

    } catch (err) {
        console.error("Failed to load model metrics for charts:", err);
    }
}

function renderROCChart(rocPoints) {
    const ctx = document.getElementById('chart-roc');
    if (!ctx) return;

    if (rocChartInstance) {
        rocChartInstance.destroy();
    }

    const labels = rocPoints.map(p => p.fpr);
    const tprData = rocPoints.map(p => p.tpr);
    const baselineData = rocPoints.map(p => p.fpr);

    rocChartInstance = new Chart(ctx, {
        type: 'line',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Random Forest Model (AUC = 0.9934)',
                    data: tprData,
                    borderColor: '#00f2fe',
                    backgroundColor: 'rgba(0, 242, 254, 0.1)',
                    fill: true,
                    tension: 0.3,
                    borderWidth: 3,
                    pointRadius: 2
                },
                {
                    label: 'Random Classifier Baseline',
                    data: baselineData,
                    borderColor: 'rgba(255, 255, 255, 0.25)',
                    borderDash: [6, 6],
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: false
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#94a3b8', font: { family: 'Inter', size: 11 } } }
            },
            scales: {
                x: {
                    title: { display: true, text: 'False Positive Rate (FPR)', color: '#64748b' },
                    ticks: { color: '#94a3b8' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                y: {
                    title: { display: true, text: 'True Positive Rate (TPR)', color: '#64748b' },
                    ticks: { color: '#94a3b8' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                }
            }
        }
    });
}

function renderFeatureImportanceChart(featureImportances) {
    const ctx = document.getElementById('chart-features');
    if (!ctx) return;

    if (featureChartInstance) {
        featureChartInstance.destroy();
    }

    // Top 8 features
    const topFeatures = featureImportances.slice(0, 8);
    const labels = topFeatures.map(f => formatFeatureLabel(f.feature));
    const dataVals = topFeatures.map(f => f.importance);

    featureChartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: 'Relative Importance Score',
                data: dataVals,
                backgroundColor: [
                    '#00f2fe', '#38bdf8', '#60a5fa', '#818cf8',
                    '#a78bfa', '#c084fc', '#e879f9', '#f472b6'
                ],
                borderRadius: 6
            }]
        },
        options: {
            indexAxis: 'y',
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                x: {
                    ticks: { color: '#94a3b8' },
                    grid: { color: 'rgba(255, 255, 255, 0.05)' }
                },
                y: {
                    ticks: { color: '#f0f4f8', font: { family: 'Inter', size: 11, weight: '600' } },
                    grid: { display: false }
                }
            }
        }
    });
}

function formatFeatureLabel(key) {
    const labelsMap = {
        'profile_pic': 'Profile Picture Present',
        'nums_length_username': 'Username Numerical Ratio',
        'fullname_words': 'Fullname Word Count',
        'nums_length_fullname': 'Fullname Numerical Ratio',
        'name_equals_username': 'Name Equals Username',
        'bio_length': 'Bio Character Length',
        'external_url': 'External Link Present',
        'private_account': 'Private Account',
        'posts_count': 'Total Posts Count',
        'followers_count': 'Followers Count',
        'following_count': 'Following Count',
        'follower_following_ratio': 'Follower/Following Ratio',
        'engagement_score': 'Engagement Score Index'
    };
    return labelsMap[key] || key;
}

// Initial trigger if tab is visible on page load
document.addEventListener('DOMContentLoaded', () => {
    if (document.getElementById('tab-metrics').classList.contains('active')) {
        renderDashboardCharts();
    }
});
