document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const navLinks = document.querySelectorAll('.nav-menu a');
    const tabContents = document.querySelectorAll('.tab-content');
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('file-input');
    const laser = document.getElementById('laser');
    const modelStatusText = document.getElementById('model-status-text');
    const modelStatusDot = document.querySelector('.model-status-dot');
    
    // Diagnosis view
    const resultPlaceholder = document.getElementById('result-placeholder');
    const resultDetails = document.getElementById('result-details');
    const origMriView = document.getElementById('orig-mri-view');
    const overlayMriView = document.getElementById('overlay-mri-view');
    const barChartContainer = document.getElementById('bar-chart-container');
    const predictTime = document.getElementById('predict-time');
    const sampleScansContainer = document.getElementById('sample-scans-container');
    
    // Training view
    const epochsInput = document.getElementById('epochs-input');
    const epochsVal = document.getElementById('epochs-val');
    const btnStartTrain = document.getElementById('btn-start-train');
    const trainStatusBadge = document.getElementById('train-status-badge');
    const trainProgressText = document.getElementById('train-progress-text');
    const trainProgressBar = document.getElementById('train-progress-bar');
    const trainLogMsg = document.getElementById('train-log-msg');
    const valLossMetric = document.getElementById('val-loss-metric');
    const valAccMetric = document.getElementById('val-acc-metric');
    
    // Toast
    const toast = document.getElementById('toast');
    const toastMsg = document.getElementById('toast-msg');
    const toastIcon = document.getElementById('toast-icon');

    let trainingChart = null;
    let isTrainingActive = false;
    let pollInterval = null;

    // --- TAB NAVIGATION SYSTEM ---
    navLinks.forEach(link => {
        link.addEventListener('click', (e) => {
            e.preventDefault();
            navLinks.forEach(l => l.classList.remove('active'));
            tabContents.forEach(tc => tc.classList.remove('active'));

            link.classList.add('active');
            const targetTab = document.querySelector(link.getAttribute('href'));
            targetTab.classList.add('active');
        });
    });

    // --- SLIDER VALUE CONTROLLER ---
    epochsInput.addEventListener('input', () => {
        epochsVal.textContent = epochsInput.value;
    });

    // --- TOAST NOTIFICATION HELPERS ---
    function showNotification(message, isError = false) {
        toastMsg.textContent = message;
        if (isError) {
            toastIcon.className = 'fa-solid fa-circle-xmark toast-icon error';
            toast.style.borderColor = 'var(--accent-red)';
        } else {
            toastIcon.className = 'fa-solid fa-circle-check toast-icon';
            toast.style.borderColor = 'var(--accent-cyan)';
        }
        toast.classList.add('show');
        setTimeout(() => {
            toast.classList.remove('show');
        }, 4000);
    }

    // --- RENDER CLASSIFICATION PROBABILITIES ---
    function renderPredictions(predictions) {
        barChartContainer.innerHTML = '';
        predictions.forEach((pred, index) => {
            const pct = (pred.probability * 100).toFixed(1);
            const row = document.createElement('div');
            row.className = `pred-row ${index === 0 ? 'primary' : ''}`;
            
            row.innerHTML = `
                <div class="pred-info">
                    <span class="pred-label">${pred.class}</span>
                    <span class="pred-pct">${pct}%</span>
                </div>
                <div class="pred-bar-bg">
                    <div class="pred-bar-fill" style="width: 0%;"></div>
                </div>
            `;
            barChartContainer.appendChild(row);
            
            // Trigger width transition for animation effect
            setTimeout(() => {
                row.querySelector('.pred-bar-fill').style.width = `${pct}%`;
            }, 100);
        });
    }

    // --- INFERENCE CALL TO BACKEND ---
    function runInference(fileBlob) {
        // Toggle scanning animation
        dropzone.classList.add('scanning');
        resultPlaceholder.classList.add('hidden');
        resultDetails.classList.add('hidden');
        predictTime.textContent = "Scanning...";
        predictTime.className = "badge highlight";
        
        const formData = new FormData();
        formData.append('file', fileBlob);

        fetch('/api/predict', {
            method: 'POST',
            body: formData
        })
        .then(response => {
            if (!response.ok) throw new Error("Inference failed.");
            return response.json();
        })
        .then(data => {
            // Update MRI views
            origMriView.src = data.original_img;
            overlayMriView.src = data.overlay_img;
            
            // Render predictions
            renderPredictions(data.predictions);
            
            // Show details
            resultDetails.classList.remove('hidden');
            predictTime.textContent = "Diagnosis Success";
            predictTime.className = "badge highlight";
            
            // Update Global Model Status based on loaded weights
            updateModelIndicator(data.is_trained);
        })
        .catch(err => {
            console.error(err);
            resultPlaceholder.classList.remove('hidden');
            predictTime.textContent = "Error";
            predictTime.className = "badge";
            showNotification("Scanning failed. Please make sure server is online.", true);
        })
        .finally(() => {
            dropzone.classList.remove('scanning');
        });
    }

    function updateModelIndicator(isTrained) {
        if (isTrained) {
            modelStatusText.textContent = "Loaded Active Weights";
            modelStatusDot.className = "status-indicator model-status-dot connected";
        } else {
            modelStatusText.textContent = "Untrained (Using Random Weights)";
            modelStatusDot.className = "status-indicator model-status-dot disconnected";
        }
    }

    // --- UPLOAD HANDLERS ---
    dropzone.addEventListener('click', () => fileInput.click());
    
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length > 0) {
            runInference(fileInput.files[0]);
        }
    });

    dropzone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropzone.style.borderColor = 'var(--accent-cyan)';
    });

    dropzone.addEventListener('dragleave', () => {
        dropzone.style.borderColor = 'rgba(6, 182, 212, 0.3)';
    });

    dropzone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropzone.style.borderColor = 'rgba(6, 182, 212, 0.3)';
        if (e.dataTransfer.files.length > 0) {
            runInference(e.dataTransfer.files[0]);
        }
    });

    // --- SAMPLE SCANS DRAWER LOADER ---
    function loadSampleScans() {
        fetch('/api/sample_scans')
        .then(res => res.json())
        .then(data => {
            sampleScansContainer.innerHTML = '';
            data.forEach(sample => {
                const card = document.createElement('div');
                card.className = 'sample-card';
                card.innerHTML = `
                    <img src="${sample.image}" alt="${sample.label}">
                    <span>${sample.label}</span>
                `;
                
                // Convert synthetic sample data URI back to blob to run inference
                card.addEventListener('click', () => {
                    fetch(sample.image)
                    .then(res => res.blob())
                    .then(blob => runInference(blob));
                });
                
                sampleScansContainer.appendChild(card);
            });
        })
        .catch(err => {
            console.error("Error loading sample scans:", err);
            sampleScansContainer.innerHTML = '<p class="text-muted" style="grid-column: 1/-1;">Could not load samples. Refresh page.</p>';
        });
    }

    // --- CHART.JS GRAPH CONTROLLER ---
    function updateChart(history) {
        if (!history || !history.train_loss) return;
        const epochs = Array.from({length: history.train_loss.length}, (_, i) => i + 1);
        
        if (trainingChart) {
            trainingChart.data.labels = epochs;
            trainingChart.data.datasets[0].data = history.train_acc;
            trainingChart.data.datasets[1].data = history.val_acc;
            trainingChart.data.datasets[2].data = history.train_loss;
            trainingChart.data.datasets[3].data = history.val_loss;
            trainingChart.update();
        } else {
            const ctx = document.getElementById('train-chart').getContext('2d');
            trainingChart = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: epochs,
                    datasets: [
                        {
                            label: 'Train Acc',
                            data: history.train_acc,
                            borderColor: '#10b981',
                            backgroundColor: 'rgba(16, 185, 129, 0.05)',
                            yAxisID: 'y-acc',
                            borderWidth: 2,
                            tension: 0.2
                        },
                        {
                            label: 'Val Acc',
                            data: history.val_acc,
                            borderColor: '#06b6d4',
                            backgroundColor: 'rgba(6, 182, 212, 0.05)',
                            yAxisID: 'y-acc',
                            borderWidth: 2.5,
                            tension: 0.2
                        },
                        {
                            label: 'Train Loss',
                            data: history.train_loss,
                            borderColor: '#ef4444',
                            borderDash: [4, 4],
                            fill: false,
                            yAxisID: 'y-loss',
                            borderWidth: 1.5,
                            tension: 0.2
                        },
                        {
                            label: 'Val Loss',
                            data: history.val_loss,
                            borderColor: '#f59e0b',
                            borderDash: [4, 4],
                            fill: false,
                            yAxisID: 'y-loss',
                            borderWidth: 1.5,
                            tension: 0.2
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        'y-acc': {
                            type: 'linear',
                            position: 'left',
                            min: 0,
                            max: 1.0,
                            grid: { color: 'rgba(255, 255, 255, 0.04)' },
                            title: { display: true, text: 'Accuracy', color: 'var(--text-muted)' },
                            ticks: { color: 'var(--text-muted)' }
                        },
                        'y-loss': {
                            type: 'linear',
                            position: 'right',
                            min: 0,
                            grid: { drawOnChartArea: false },
                            title: { display: true, text: 'Loss', color: 'var(--text-muted)' },
                            ticks: { color: 'var(--text-muted)' }
                        },
                        x: {
                            grid: { color: 'rgba(255, 255, 255, 0.04)' },
                            title: { display: true, text: 'Epoch', color: 'var(--text-muted)' },
                            ticks: { color: 'var(--text-muted)' }
                        }
                    },
                    plugins: {
                        legend: {
                            labels: { color: 'var(--text-primary)', font: { family: 'Outfit' } }
                        }
                    }
                }
            });
        }
    }

    // --- TRAINING LOGIC / POLLING SYSTEM ---
    function pollTrainingStatus() {
        fetch('/api/train_status')
        .then(res => res.json())
        .then(data => {
            // Update Indicators & Text
            trainLogMsg.textContent = data.message;
            
            if (data.status === 'training') {
                isTrainingActive = true;
                btnStartTrain.disabled = true;
                btnStartTrain.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Optimizing CNN Network...';
                
                // Update badge and indicator dot
                trainStatusBadge.textContent = 'Training';
                trainStatusBadge.className = 'badge-status training';
                modelStatusDot.className = 'status-indicator model-status-dot training';
                modelStatusText.textContent = `Optimizing (Epoch ${data.epoch}/${data.total_epochs})`;
                
                // Update progress metrics
                const pct = Math.round((data.epoch / data.total_epochs) * 100);
                trainProgressText.textContent = `${pct}%`;
                trainProgressBar.style.width = `${pct}%`;
                
                valLossMetric.textContent = data.current_val_loss ? data.current_val_loss.toFixed(4) : 'Computing...';
                valAccMetric.textContent = data.current_val_acc ? `${(data.current_val_acc * 100).toFixed(1)}%` : 'Computing...';
                
                // Re-render chart if current history data exists
                if (data.history) {
                    updateChart(data.history);
                }
            } else if (data.status === 'completed') {
                if (isTrainingActive) {
                    showNotification("CNN Model trained and weights successfully serialized!");
                    isTrainingActive = false;
                }
                
                btnStartTrain.disabled = false;
                btnStartTrain.innerHTML = '<i class="fa-solid fa-microchip"></i> Start Model Training';
                
                trainStatusBadge.textContent = 'Completed';
                trainStatusBadge.className = 'badge-status completed';
                modelStatusDot.className = 'status-indicator model-status-dot connected';
                modelStatusText.textContent = 'Loaded Active Weights';
                
                trainProgressText.textContent = '100%';
                trainProgressBar.style.width = '100%';
                
                valLossMetric.textContent = data.current_val_loss.toFixed(4);
                valAccMetric.textContent = `${(data.current_val_acc * 100).toFixed(1)}%`;
                
                if (data.history) {
                    updateChart(data.history);
                }
                
                if (pollInterval) {
                    clearInterval(pollInterval);
                    pollInterval = null;
                }
            } else if (data.status === 'error') {
                isTrainingActive = false;
                btnStartTrain.disabled = false;
                btnStartTrain.innerHTML = '<i class="fa-solid fa-microchip"></i> Start Model Training';
                trainStatusBadge.textContent = 'Error';
                trainStatusBadge.className = 'badge-status error';
                modelStatusDot.className = 'status-indicator model-status-dot disconnected';
                modelStatusText.textContent = 'Training Error';
                showNotification("Model training failed. See terminal output.", true);
                
                if (pollInterval) {
                    clearInterval(pollInterval);
                    pollInterval = null;
                }
            }
        })
        .catch(err => {
            console.error("Status polling failed:", err);
        });
    }

    btnStartTrain.addEventListener('click', () => {
        const epochs = parseInt(epochsInput.value);
        
        btnStartTrain.disabled = true;
        btnStartTrain.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Initializing thread...';
        
        fetch('/api/train', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ epochs: epochs })
        })
        .then(res => {
            if (!res.ok) throw new Error("Could not start training.");
            return res.json();
        })
        .then(data => {
            showNotification("Optimization pipeline dispatched.");
            isTrainingActive = true;
            // Setup regular status updates
            if (pollInterval) clearInterval(pollInterval);
            pollInterval = setInterval(pollTrainingStatus, 1000);
        })
        .catch(err => {
            btnStartTrain.disabled = false;
            btnStartTrain.innerHTML = '<i class="fa-solid fa-microchip"></i> Start Model Training';
            showNotification("Failed to start training session.", true);
        });
    });

    // --- STARTUP LOGIC ---
    loadSampleScans();
    // Initial check if model is already trained or training is active
    pollTrainingStatus();
});
