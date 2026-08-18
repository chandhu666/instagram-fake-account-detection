/* ==========================================================================
   InstaShield AI - Application Frontend JS Logic
   ========================================================================== */

let currentProcessedCSVData = null;

// Tab Switcher
function switchTab(tabId) {
    document.querySelectorAll('.tab-btn').forEach(btn => btn.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(content => content.classList.remove('active'));

    const activeBtn = Array.from(document.querySelectorAll('.tab-btn')).find(b => b.getAttribute('onclick').includes(tabId));
    if (activeBtn) activeBtn.classList.add('active');

    const activeContent = document.getElementById(`tab-${tabId}`);
    if (activeContent) activeContent.classList.add('active');

    if (tabId === 'metrics' && typeof renderDashboardCharts === 'function') {
        renderDashboardCharts();
    }
}

// Preset Loader
function loadPreset(type) {
    if (type === 'fake') {
        document.getElementById('profile_pic').value = "0";
        document.getElementById('nums_length_username').value = "0.72";
        document.getElementById('fullname_words').value = "0";
        document.getElementById('nums_length_fullname').value = "0.50";
        document.getElementById('name_equals_username').value = "1";
        document.getElementById('bio_length').value = "2";
        document.getElementById('external_url').value = "1";
        document.getElementById('private_account').value = "0";
        document.getElementById('posts_count').value = "1";
        document.getElementById('followers_count').value = "35";
        document.getElementById('following_count').value = "4200";
    } else if (type === 'genuine') {
        document.getElementById('profile_pic').value = "1";
        document.getElementById('nums_length_username').value = "0.05";
        document.getElementById('fullname_words').value = "2";
        document.getElementById('nums_length_fullname').value = "0.00";
        document.getElementById('name_equals_username').value = "0";
        document.getElementById('bio_length').value = "85";
        document.getElementById('external_url').value = "0";
        document.getElementById('private_account').value = "1";
        document.getElementById('posts_count').value = "340";
        document.getElementById('followers_count').value = "1850";
        document.getElementById('following_count').value = "620";
    }
}

// Handle Single Account Form Predict
async function handleSinglePredict(event) {
    event.preventDefault();
    const btn = document.getElementById('btn-predict-submit');
    const originalText = btn.innerText;
    btn.innerText = "⚡ Analyzing Features with AI...";
    btn.disabled = true;

    const form = document.getElementById('prediction-form');
    const formData = new FormData(form);
    const payload = {};
    formData.forEach((value, key) => { payload[key] = value; });

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });
        const res = await response.json();

        if (res.success) {
            renderPredictionResult(res.data);
        } else {
            alert("Prediction Error: " + res.error);
        }
    } catch (err) {
        alert("Server error connecting to ML backend.");
        console.error(err);
    } finally {
        btn.innerText = originalText;
        btn.disabled = false;
    }
}

// Render Prediction Gauge & XAI Explanations
function renderPredictionResult(data) {
    const outputSection = document.getElementById('output-section');
    outputSection.style.display = 'grid';

    const riskBadge = document.getElementById('result-risk-badge');
    const probDisplay = document.getElementById('result-probability');
    const statusText = document.getElementById('result-status-text');
    const explanationsList = document.getElementById('explanations-list');

    riskBadge.className = `risk-badge risk-${data.risk_color}`;
    riskBadge.innerText = data.risk_level;

    probDisplay.innerText = `${data.fake_probability}%`;
    statusText.innerText = `Classification: ${data.prediction} (${data.fake_probability}% Fake Confidence)`;

    // Render XAI Explanations
    explanationsList.innerHTML = '';
    if (data.explanations && data.explanations.length > 0) {
        data.explanations.forEach(exp => {
            const item = document.createElement('div');
            const impactClass = exp.impact === 'Suspicious' ? 'exp-suspicious' : 'exp-authentic';
            const icon = exp.impact === 'Suspicious' ? '⚠️' : '✅';
            
            item.className = `explanation-item ${impactClass}`;
            item.innerHTML = `
                <div style="font-size: 1.2rem;">${icon}</div>
                <div>
                    <div class="exp-title">${exp.factor}</div>
                    <div class="exp-desc">${exp.description}</div>
                </div>
            `;
            explanationsList.appendChild(item);
        });
    } else {
        explanationsList.innerHTML = '<p style="font-size: 0.85rem; color: var(--text-muted);">No suspicious behavioral anomalies detected.</p>';
    }

    // Scroll smoothly to results
    outputSection.scrollIntoView({ behavior: 'smooth' });
}

// Batch File Drag and Drop Handlers
const dropzone = document.getElementById('dropzone');
if (dropzone) {
    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) {
        e.preventDefault();
        e.stopPropagation();
    }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => dropzone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => dropzone.classList.remove('dragover'), false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            uploadBatchCSV(files[0]);
        }
    });
}

function handleBatchFileUpload(event) {
    const file = event.target.files[0];
    if (file) {
        uploadBatchCSV(file);
    }
}

async function uploadBatchCSV(file) {
    const formData = new FormData();
    formData.append('file', file);

    const dropzoneEl = document.getElementById('dropzone');
    const originalHTML = dropzoneEl.innerHTML;
    dropzoneEl.innerHTML = '<h3 style="color: var(--primary-cyan);">⏳ Processing Batch Account Predictions...</h3>';

    try {
        const response = await fetch('/batch-predict', {
            method: 'POST',
            body: formData
        });
        const res = await response.json();

        if (res.success) {
            currentProcessedCSVData = res.csv_data;
            renderBatchResults(res);
        } else {
            alert("CSV Audit Error: " + res.error);
        }
    } catch (err) {
        alert("Failed to process CSV upload.");
        console.error(err);
    } finally {
        dropzoneEl.innerHTML = originalHTML;
    }
}

function renderBatchResults(data) {
    const resultsArea = document.getElementById('batch-results-area');
    resultsArea.style.display = 'block';

    document.getElementById('batch-stat-total').innerText = data.summary.total;
    document.getElementById('batch-stat-fake').innerText = data.summary.fake_count;
    document.getElementById('batch-stat-gen').innerText = data.summary.genuine_count;
    document.getElementById('batch-stat-pct').innerText = `${data.summary.fake_percentage}%`;

    // Render Preview Table Headers
    const headerRow = document.getElementById('table-header-row');
    headerRow.innerHTML = '';
    data.columns.forEach(col => {
        const th = document.createElement('th');
        th.innerText = col;
        headerRow.appendChild(th);
    });

    // Render Preview Table Body Rows
    const tbody = document.getElementById('table-body-rows');
    tbody.innerHTML = '';
    data.preview.forEach(row => {
        const tr = document.createElement('tr');
        data.columns.forEach(col => {
            const td = document.createElement('td');
            if (col === 'prediction') {
                const color = row[col] === 'Fake Account' ? 'var(--accent-danger)' : 'var(--accent-green)';
                td.innerHTML = `<span style="color: ${color}; font-weight: 700;">${row[col]}</span>`;
            } else if (col === 'risk_level') {
                const bgClass = row[col] === 'HIGH' ? 'risk-danger' : row[col] === 'MODERATE' ? 'risk-warning' : 'risk-success';
                td.innerHTML = `<span class="badge ${bgClass}" style="padding: 2px 8px; font-size: 0.75rem;">${row[col]}</span>`;
            } else {
                td.innerText = row[col] !== undefined ? row[col] : '';
            }
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });

    resultsArea.scrollIntoView({ behavior: 'smooth' });
}

function downloadProcessedCSV() {
    if (!currentProcessedCSVData) return;
    const blob = new Blob([currentProcessedCSVData], { type: 'text/csv' });
    const url = window.URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.setAttribute('hidden', '');
    a.setAttribute('href', url);
    a.setAttribute('download', 'instagram_batch_audit_results.csv');
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
}
