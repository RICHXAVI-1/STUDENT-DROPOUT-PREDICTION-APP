// main.js - Main JavaScript functions for the application

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    const tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Initialize popovers
    const popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
    const popoverList = popoverTriggerList.map(function (popoverTriggerEl) {
        return new bootstrap.Popover(popoverTriggerEl);
    });

    // Dataset selection for model training
    const datasetSelect = document.getElementById('dataset-select');
    if (datasetSelect) {
        datasetSelect.addEventListener('change', function() {
            const datasetId = this.value;
            if (datasetId) {
                fetchDatasetColumns(datasetId);
            } else {
                // Clear target column select
                const targetSelect = document.getElementById('target-column-select');
                if (targetSelect) {
                    targetSelect.innerHTML = '<option value="">Select Target Column</option>';
                    targetSelect.disabled = true;
                }
            }
        });
    }

    // Model selection for prediction
    const modelSelect = document.getElementById('model-select');
    if (modelSelect) {
        modelSelect.addEventListener('change', function() {
            const modelId = this.value;
            if (modelId) {
                fetchModelForm(modelId);
            } else {
                // Clear prediction form
                const predictionFormContainer = document.getElementById('prediction-form-container');
                if (predictionFormContainer) {
                    predictionFormContainer.innerHTML = '<div class="alert alert-info">Please select a model first</div>';
                }
            }
        });
    }

    // Initialize any visualizations on the page
    initializeVisualizations();
});

/**
 * Fetch dataset columns for the selected dataset
 * @param {string} datasetId - ID of the selected dataset
 */
function fetchDatasetColumns(datasetId) {
    fetch(`/get_dataset_columns?dataset_id=${datasetId}`)
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            // Populate target column dropdown
            const targetSelect = document.getElementById('target-column-select');
            if (targetSelect) {
                targetSelect.innerHTML = '<option value="">Select Target Column</option>';
                
                // Add columns to dropdown
                data.columns.forEach(column => {
                    const option = document.createElement('option');
                    option.value = column.name;
                    option.textContent = `${column.name} (${column.type})`;
                    targetSelect.appendChild(option);
                });
                
                targetSelect.disabled = false;
            }
            
            // Show column info if container exists
            const columnInfoContainer = document.getElementById('column-info-container');
            if (columnInfoContainer) {
                let html = '<h3>Column Information</h3>';
                html += '<div class="table-responsive"><table class="table table-striped">';
                html += '<thead><tr><th>Name</th><th>Type</th><th>Unique Values</th><th>Missing Values</th></tr></thead>';
                html += '<tbody>';
                
                data.columns.forEach(column => {
                    html += `<tr>
                        <td>${column.name}</td>
                        <td>${column.type}</td>
                        <td>${column.unique_values}</td>
                        <td>${column.missing_count} (${column.missing_percent.toFixed(2)}%)</td>
                    </tr>`;
                });
                
                html += '</tbody></table></div>';
                columnInfoContainer.innerHTML = html;
            }
        })
        .catch(error => {
            console.error('Error fetching dataset columns:', error);
            const targetSelect = document.getElementById('target-column-select');
            if (targetSelect) {
                targetSelect.innerHTML = '<option value="">Error loading columns</option>';
                targetSelect.disabled = true;
            }
        });
}

/**
 * Fetch prediction form for the selected model
 * @param {string} modelId - ID of the selected model
 */
function fetchModelForm(modelId) {
    fetch(`/get_model_form?model_id=${modelId}`)
        .then(response => {
            if (!response.ok) {
                throw new Error('Network response was not ok');
            }
            return response.json();
        })
        .then(data => {
            // Populate prediction form
            const predictionFormContainer = document.getElementById('prediction-form-container');
            if (predictionFormContainer) {
                if (data.error) {
                    predictionFormContainer.innerHTML = `<div class="alert alert-danger">${data.error}</div>`;
                    return;
                }
                
                let html = '<div class="card mb-4">';
                html += '<div class="card-header"><h4>Enter Student Information</h4></div>';
                html += '<div class="card-body">';
                
                // Optional student identifier
                html += `<div class="mb-3">
                    <label for="student-identifier" class="form-label">Student Identifier (optional)</label>
                    <input type="text" class="form-control" id="student-identifier" name="student_identifier" placeholder="Enter student ID or name">
                </div>`;
                
                // Create form fields based on the form_fields data
                data.form_fields.forEach(field => {
                    html += `<div class="mb-3">
                        <label for="${field.name}" class="form-label">${field.label}</label>`;
                    
                    if (field.type === 'select') {
                        html += `<select class="form-select" id="${field.name}" name="${field.name}"`;
                        if (field.required) html += ' required';
                        html += '>';
                        html += '<option value="">Select...</option>';
                        
                        field.options.forEach(option => {
                            html += `<option value="${option.value}">${option.label}</option>`;
                        });
                        
                        html += '</select>';
                    } else if (field.type === 'number') {
                        html += `<input type="${field.type}" class="form-control" id="${field.name}" name="${field.name}"`;
                        
                        if (field.options.min !== null) html += ` min="${field.options.min}"`;
                        if (field.options.max !== null) html += ` max="${field.options.max}"`;
                        if (field.options.step) html += ` step="${field.options.step}"`;
                        if (field.required) html += ' required';
                        
                        html += '>';
                    } else {
                        html += `<input type="${field.type}" class="form-control" id="${field.name}" name="${field.name}"`;
                        if (field.required) html += ' required';
                        html += '>';
                    }
                    
                    html += '</div>';
                });
                
                html += '</div>'; // card-body
                html += '</div>'; // card
                
                html += '<div class="d-grid gap-2">';
                html += '<button type="submit" class="btn btn-primary btn-lg">Make Prediction</button>';
                html += '</div>';
                
                predictionFormContainer.innerHTML = html;
            }
        })
        .catch(error => {
            console.error('Error fetching model form:', error);
            const predictionFormContainer = document.getElementById('prediction-form-container');
            if (predictionFormContainer) {
                predictionFormContainer.innerHTML = `<div class="alert alert-danger">Error loading form: ${error.message}</div>`;
            }
        });
}

/**
 * Initialize visualizations on the page
 */
function initializeVisualizations() {
    // Get data summary from the hidden field if it exists
    const dataSummaryElement = document.getElementById('data-summary');
    if (dataSummaryElement) {
        try {
            const dataSummary = JSON.parse(dataSummaryElement.value);
            
            // Create target distribution chart if data exists
            if (dataSummary.target_distribution) {
                createPieChart('target-distribution-chart', 
                               'Target Distribution', 
                               dataSummary.target_distribution.labels, 
                               dataSummary.target_distribution.counts);
            }
            
            // Create correlation heatmap if data exists
            if (dataSummary.correlation) {
                createCorrelationHeatmap('correlation-chart', 
                                        'Feature Correlation Matrix', 
                                        dataSummary.correlation.labels, 
                                        dataSummary.correlation.data);
            }
            
            // Create age distribution chart if data exists
            if (dataSummary.age_distribution) {
                createBarChart('age-distribution-chart', 
                              'Age Distribution', 
                              dataSummary.age_distribution.labels, 
                              dataSummary.age_distribution.counts,
                              'Age', 'Count');
            }
            
            // Create gender distribution chart if data exists
            if (dataSummary.gender_distribution) {
                createPieChart('gender-distribution-chart', 
                              'Gender Distribution', 
                              dataSummary.gender_distribution.labels, 
                              dataSummary.gender_distribution.counts);
            }
            
            // Create GPA distribution chart if data exists
            if (dataSummary.gpa_distribution) {
                createBarChart('gpa-distribution-chart', 
                              'GPA Distribution', 
                              dataSummary.gpa_distribution.labels, 
                              dataSummary.gpa_distribution.counts,
                              'GPA Range', 'Count');
            }
        } catch (error) {
            console.error('Error parsing data summary:', error);
        }
    }
}

/**
 * Create a pie chart
 * @param {string} elementId - ID of the canvas element
 * @param {string} title - Chart title
 * @param {Array} labels - Chart labels
 * @param {Array} data - Chart data
 */
function createPieChart(elementId, title, labels, data) {
    const element = document.getElementById(elementId);
    if (!element) return;
    
    // Generate random colors based on the number of data points
    const colors = generateColors(data.length);
    
    new Chart(element, {
        type: 'pie',
        data: {
            labels: labels,
            datasets: [{
                data: data,
                backgroundColor: colors,
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            plugins: {
                legend: {
                    position: 'right',
                },
                title: {
                    display: true,
                    text: title
                }
            }
        }
    });
}

/**
 * Create a bar chart
 * @param {string} elementId - ID of the canvas element
 * @param {string} title - Chart title
 * @param {Array} labels - Chart labels
 * @param {Array} data - Chart data
 * @param {string} xAxisLabel - X-axis label
 * @param {string} yAxisLabel - Y-axis label
 */
function createBarChart(elementId, title, labels, data, xAxisLabel, yAxisLabel) {
    const element = document.getElementById(elementId);
    if (!element) return;
    
    new Chart(element, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [{
                label: title,
                data: data,
                backgroundColor: 'rgba(54, 162, 235, 0.6)',
                borderColor: 'rgba(54, 162, 235, 1)',
                borderWidth: 1
            }]
        },
        options: {
            responsive: true,
            plugins: {
                title: {
                    display: true,
                    text: title
                },
                legend: {
                    display: false
                }
            },
            scales: {
                x: {
                    title: {
                        display: true,
                        text: xAxisLabel
                    }
                },
                y: {
                    title: {
                        display: true,
                        text: yAxisLabel
                    },
                    beginAtZero: true
                }
            }
        }
    });
}

/**
 * Create a correlation heatmap
 * @param {string} elementId - ID of the canvas element
 * @param {string} title - Chart title
 * @param {Array} labels - Feature labels
 * @param {Array} data - Correlation matrix data
 */
function createCorrelationHeatmap(elementId, title, labels, data) {
    const element = document.getElementById(elementId);
    if (!element) return;
    
    // Prepare data for heatmap
    const datasets = [];
    
    for (let i = 0; i < data.length; i++) {
        const rowData = [];
        for (let j = 0; j < data[i].length; j++) {
            rowData.push({
                x: labels[j],
                y: labels[i],
                v: data[i][j]
            });
        }
        datasets.push(...rowData);
    }
    
    new Chart(element, {
        type: 'matrix',
        data: {
            datasets: [{
                label: 'Correlation Matrix',
                data: datasets,
                backgroundColor(context) {
                    const value = context.dataset.data[context.dataIndex].v;
                    const alpha = Math.abs(value);
                    return value < 0 
                        ? `rgba(220, 53, 69, ${alpha})` // Red for negative correlations
                        : `rgba(25, 135, 84, ${alpha})`; // Green for positive correlations
                },
                borderColor: 'white',
                borderWidth: 1,
                width: ({chart}) => (chart.chartArea || {}).width / labels.length - 1,
                height: ({chart}) => (chart.chartArea || {}).height / labels.length - 1
            }]
        },
        options: {
            responsive: true,
            plugins: {
                title: {
                    display: true,
                    text: title
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            const data = context.dataset.data[context.dataIndex];
                            return [`${data.x} vs ${data.y}`, `Correlation: ${data.v.toFixed(2)}`];
                        }
                    }
                }
            },
            scales: {
                x: {
                    type: 'category',
                    labels: labels,
                    offset: true,
                    ticks: {
                        display: true
                    },
                    grid: {
                        display: false
                    }
                },
                y: {
                    type: 'category',
                    labels: labels,
                    offset: true,
                    ticks: {
                        display: true
                    },
                    grid: {
                        display: false
                    }
                }
            }
        }
    });
}

/**
 * Generate random colors for charts
 * @param {number} count - Number of colors to generate
 * @returns {Array} Array of color strings
 */
function generateColors(count) {
    const colors = [];
    const baseColors = [
        'rgba(54, 162, 235, 0.8)',   // blue
        'rgba(255, 99, 132, 0.8)',   // red
        'rgba(75, 192, 192, 0.8)',   // green
        'rgba(255, 159, 64, 0.8)',   // orange
        'rgba(153, 102, 255, 0.8)',  // purple
        'rgba(255, 206, 86, 0.8)',   // yellow
        'rgba(199, 199, 199, 0.8)',  // gray
        'rgba(83, 102, 255, 0.8)',   // indigo
        'rgba(255, 159, 243, 0.8)',  // pink
        'rgba(0, 204, 150, 0.8)'     // teal
    ];
    
    // If we need more colors than our base set, generate them randomly
    if (count <= baseColors.length) {
        return baseColors.slice(0, count);
    } else {
        // Use base colors first
        colors.push(...baseColors);
        
        // Generate additional random colors
        for (let i = baseColors.length; i < count; i++) {
            const r = Math.floor(Math.random() * 200);
            const g = Math.floor(Math.random() * 200);
            const b = Math.floor(Math.random() * 200);
            colors.push(`rgba(${r}, ${g}, ${b}, 0.8)`);
        }
        
        return colors;
    }
}
