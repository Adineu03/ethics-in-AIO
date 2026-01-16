"""
Heart Disease Model Card & Risk Register Dashboard
Built with Dash and Plotly
"""
import dash
from dash import dcc, html, dash_table, callback, Output, Input, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from ml_pipeline import (
    load_and_preprocess_data, train_models, compute_subgroup_metrics,
    train_models_with_mitigation, find_optimal_threshold, apply_threshold,
    get_feature_importance, compute_subgroup_metrics_mitigated
)
from model_card import generate_model_card, generate_risk_register, get_risk_color

# Load data and train models
print("Loading data and training models...")
df, model_df, feature_cols = load_and_preprocess_data()

# Original models (no mitigation)
results, scaler, X_test, y_test = train_models(model_df, feature_cols)
subgroup_metrics = compute_subgroup_metrics(df, model_df, results, feature_cols, scaler)

# Mitigated models (with SMOTE)
print("Training mitigated models...")
results_mitigated, scaler_mitigated, X_test_mitigated, y_test_mitigated, train_orig, train_balanced = train_models_with_mitigation(model_df, feature_cols)

# Find optimal threshold for best model
best_model_name = 'Logistic Regression'
y_prob_mitigated = results_mitigated[best_model_name]['y_prob']
optimal_threshold, precisions, recalls, thresholds = find_optimal_threshold(y_test_mitigated, y_prob_mitigated)

# Get feature importance
feature_importance_df = get_feature_importance(
    results_mitigated[best_model_name]['model'], 
    feature_cols, 
    best_model_name
)

# Compute mitigated subgroup metrics
subgroup_metrics_mitigated = compute_subgroup_metrics_mitigated(
    df, model_df, 
    results_mitigated[best_model_name]['model'],
    feature_cols, scaler_mitigated, optimal_threshold
)

# Generate risk registers
risk_register_pre = generate_risk_register(mitigated=False)
risk_register_post = generate_risk_register(mitigated=True)

# Model card with mitigated results
model_card_df = generate_model_card(results_mitigated, subgroup_metrics_mitigated, best_model_name)

print("Ready!")

# Initialize Dash app
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.FLATLY],
    suppress_callback_exceptions=True
)
app.title = "Heart Disease Model Card & Risk Register"

# Color scheme
COLORS = {
    'primary': '#2c3e50',
    'secondary': '#3498db',
    'success': '#27ae60',
    'danger': '#e74c3c',
    'warning': '#f39c12',
    'light': '#ecf0f1',
    'dark': '#2c3e50'
}


# ============== HELPER FUNCTIONS ==============

def create_metric_card(title, value, color=COLORS['primary'], subtitle=None):
    """Create a styled metric card."""
    body_content = [
        html.H2(value, className="text-center mb-0", style={'color': color, 'fontWeight': 'bold'}),
        html.P(title, className="text-center text-muted mb-0")
    ]
    if subtitle:
        body_content.append(html.Small(subtitle, className="text-center d-block text-muted"))
    
    return dbc.Card([
        dbc.CardBody(body_content)
    ], className="shadow-sm h-100")


def create_comparison_card(title, before, after, color=COLORS['primary']):
    """Create a before/after comparison card."""
    change = after - before
    change_color = COLORS['success'] if change > 0 else COLORS['danger'] if change < 0 else COLORS['primary']
    change_icon = "↑" if change > 0 else "↓" if change < 0 else "→"
    
    return dbc.Card([
        dbc.CardBody([
            html.P(title, className="text-center text-muted mb-1", style={'fontSize': '0.9rem'}),
            html.Div([
                html.Span(f"{before:.1%}", style={'color': COLORS['danger'], 'fontSize': '1.1rem'}),
                html.Span(" → ", style={'color': '#666'}),
                html.Span(f"{after:.1%}", style={'color': COLORS['success'], 'fontSize': '1.1rem', 'fontWeight': 'bold'}),
            ], className="text-center"),
            html.Small(f"{change_icon} {abs(change):.1%}", className="text-center d-block", style={'color': change_color})
        ])
    ], className="shadow-sm h-100")


def create_overview_charts():
    """Create overview tab charts."""
    fig_age = px.histogram(
        df, x='age', nbins=20, 
        title='Age Distribution',
        color_discrete_sequence=[COLORS['secondary']]
    )
    fig_age.update_layout(xaxis_title='Age', yaxis_title='Count', template='plotly_white', height=300)
    
    gender_counts = df['sex'].value_counts()
    fig_gender = px.pie(
        values=gender_counts.values, names=gender_counts.index,
        title='Gender Distribution',
        color_discrete_sequence=[COLORS['secondary'], COLORS['danger']]
    )
    fig_gender.update_layout(template='plotly_white', height=300)
    
    target_counts = df['target'].value_counts()
    fig_target = px.pie(
        values=target_counts.values, 
        names=['No Disease', 'Disease'],
        title='Disease Prevalence',
        color_discrete_sequence=[COLORS['success'], COLORS['danger']]
    )
    fig_target.update_layout(template='plotly_white', height=300)
    
    dataset_counts = df['dataset'].value_counts()
    fig_dataset = px.bar(
        x=dataset_counts.index, y=dataset_counts.values,
        title='Samples by Source',
        color_discrete_sequence=[COLORS['secondary']]
    )
    fig_dataset.update_layout(xaxis_title='Dataset', yaxis_title='Count', template='plotly_white', height=300)
    
    return fig_age, fig_gender, fig_target, fig_dataset


def create_model_comparison_chart(results_dict):
    """Create model comparison bar chart."""
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    model_names = list(results_dict.keys())
    
    fig = go.Figure()
    colors = [COLORS['secondary'], COLORS['success'], COLORS['warning']]
    
    for i, model in enumerate(model_names):
        fig.add_trace(go.Bar(
            name=model,
            x=metrics,
            y=[results_dict[model][m] for m in metrics],
            marker_color=colors[i]
        ))
    
    fig.update_layout(
        title='Model Comparison',
        barmode='group',
        template='plotly_white',
        yaxis_title='Score',
        yaxis_range=[0, 1],
        height=400
    )
    return fig


def create_confusion_matrix_chart(cm, title):
    """Create confusion matrix heatmap."""
    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['No Disease', 'Disease'],
        y=['No Disease', 'Disease'],
        color_continuous_scale='Blues',
        text_auto=True
    )
    fig.update_layout(title=title, template='plotly_white', height=350)
    return fig


def create_roc_chart(results_dict):
    """Create ROC curves for all models."""
    fig = go.Figure()
    colors = [COLORS['secondary'], COLORS['success'], COLORS['warning']]
    
    for i, (name, res) in enumerate(results_dict.items()):
        fig.add_trace(go.Scatter(
            x=res['fpr'], y=res['tpr'],
            name=f"{name} (AUC={res['auc']:.3f})",
            line=dict(color=colors[i], width=2)
        ))
    
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        name='Random',
        line=dict(color='gray', dash='dash')
    ))
    
    fig.update_layout(
        title='ROC Curves',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        template='plotly_white',
        height=400
    )
    return fig


def create_fairness_charts(subgroup_data):
    """Create fairness analysis charts."""
    gender_data = []
    for gender, metrics in subgroup_data['gender'].items():
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            gender_data.append({'Group': gender, 'Metric': metric.capitalize(), 'Value': metrics[metric]})
    
    fig_gender = px.bar(
        pd.DataFrame(gender_data),
        x='Metric', y='Value', color='Group',
        barmode='group',
        title='Performance by Gender',
        color_discrete_sequence=[COLORS['secondary'], COLORS['danger']]
    )
    fig_gender.update_layout(template='plotly_white', yaxis_range=[0, 1], height=350)
    
    age_data = []
    for age_group, metrics in subgroup_data['age'].items():
        for metric in ['accuracy', 'precision', 'recall', 'f1']:
            age_data.append({'Group': age_group, 'Metric': metric.capitalize(), 'Value': metrics[metric]})
    
    fig_age = px.bar(
        pd.DataFrame(age_data),
        x='Metric', y='Value', color='Group',
        barmode='group',
        title='Performance by Age Group',
        color_discrete_sequence=[COLORS['success'], COLORS['warning']]
    )
    fig_age.update_layout(template='plotly_white', yaxis_range=[0, 1], height=350)
    
    return fig_gender, fig_age


# ============== LAYOUT COMPONENTS ==============

# Header
header = dbc.Navbar(
    dbc.Container([
        dbc.Row([
            dbc.Col(html.Span("🫀", style={'fontSize': '2rem'}), width="auto"),
            dbc.Col([
                html.H4("Heart Disease Model Card & Risk Register", className="mb-0 text-white"),
                html.Small("UCI Heart Disease Dataset Analysis", className="text-light")
            ])
        ], align="center")
    ], fluid=True),
    color="dark",
    dark=True,
    className="mb-4"
)

# Tabs
tabs = dbc.Tabs([
    dbc.Tab(label="📊 Overview", tab_id="overview"),
    dbc.Tab(label="🎯 Model Performance", tab_id="performance"),
    dbc.Tab(label="⚖️ Fairness Analysis", tab_id="fairness"),
    dbc.Tab(label="🛠️ Mitigation Actions", tab_id="mitigation"),
    dbc.Tab(label="📋 Model Card", tab_id="model-card"),
    dbc.Tab(label="⚠️ Risk Register", tab_id="risk-register"),
], id="tabs", active_tab="overview", className="mb-4")

# Overview Tab Content
fig_age, fig_gender, fig_target, fig_dataset = create_overview_charts()

overview_content = dbc.Container([
    dbc.Row([
        dbc.Col(create_metric_card("Total Samples", f"{len(df):,}"), md=3),
        dbc.Col(create_metric_card("Features", "16"), md=3),
        dbc.Col(create_metric_card("No Disease", f"{(df['target']==0).sum():,}", COLORS['success']), md=3),
        dbc.Col(create_metric_card("Disease", f"{(df['target']==1).sum():,}", COLORS['danger']), md=3),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_age))), md=6),
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_gender))), md=6),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_target))), md=6),
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_dataset))), md=6),
    ]),
], fluid=True)

# Performance Tab Content
fig_comparison = create_model_comparison_chart(results)
fig_roc = create_roc_chart(results)

performance_content = dbc.Container([
    dbc.Row([
        dbc.Col([
            html.Label("Select Model:", className="fw-bold"),
            dcc.Dropdown(
                id='model-selector',
                options=[{'label': m, 'value': m} for m in results.keys()],
                value='Logistic Regression',
                clearable=False
            )
        ], md=4)
    ], className="mb-4"),
    html.Div(id='performance-metrics'),
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(id='confusion-matrix'))), md=5),
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_comparison))), md=7),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_roc))), md=12),
    ]),
], fluid=True)

# Fairness Tab Content
fig_gender_fairness, fig_age_fairness = create_fairness_charts(subgroup_metrics)

disparity_data = []
for gender, metrics in subgroup_metrics['gender'].items():
    disparity_data.append({
        'Group': gender, 'Type': 'Gender',
        'Accuracy': f"{metrics['accuracy']:.2%}",
        'FPR': f"{metrics['fpr']:.2%}",
        'FNR': f"{metrics['fnr']:.2%}",
        'Count': metrics['count']
    })
for age_group, metrics in subgroup_metrics['age'].items():
    disparity_data.append({
        'Group': age_group, 'Type': 'Age',
        'Accuracy': f"{metrics['accuracy']:.2%}",
        'FPR': f"{metrics['fpr']:.2%}",
        'FNR': f"{metrics['fnr']:.2%}",
        'Count': metrics['count']
    })

fairness_content = dbc.Container([
    dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_gender_fairness))), md=6),
        dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_age_fairness))), md=6),
    ], className="mb-4"),
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("Disparity Metrics (Pre-Mitigation)", className="mb-0")),
                dbc.CardBody([
                    dash_table.DataTable(
                        data=disparity_data,
                        columns=[{'name': c, 'id': c} for c in ['Group', 'Type', 'Accuracy', 'FPR', 'FNR', 'Count']],
                        style_header={'backgroundColor': COLORS['primary'], 'color': 'white', 'fontWeight': 'bold'},
                        style_cell={'textAlign': 'center', 'padding': '10px'},
                        style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': COLORS['light']}]
                    )
                ])
            ])
        ], md=12)
    ])
], fluid=True)


# ============== MITIGATION TAB ==============

# Class imbalance chart
class_counts_orig = pd.Series(train_orig[1]).value_counts().sort_index()
class_counts_balanced = pd.Series(train_balanced[1]).value_counts().sort_index()

fig_class_balance = make_subplots(rows=1, cols=2, subplot_titles=('Before SMOTE', 'After SMOTE'))
fig_class_balance.add_trace(
    go.Bar(x=['No Disease', 'Disease'], y=class_counts_orig.values, marker_color=[COLORS['success'], COLORS['danger']]),
    row=1, col=1
)
fig_class_balance.add_trace(
    go.Bar(x=['No Disease', 'Disease'], y=class_counts_balanced.values, marker_color=[COLORS['success'], COLORS['danger']]),
    row=1, col=2
)
fig_class_balance.update_layout(title='Class Balance: SMOTE Applied', template='plotly_white', height=300, showlegend=False)

# Feature importance chart
fig_importance = px.bar(
    feature_importance_df.head(10),
    x='Importance', y='Feature',
    orientation='h',
    title='Top 10 Feature Importance (Logistic Regression)',
    color_discrete_sequence=[COLORS['secondary']]
)
fig_importance.update_layout(template='plotly_white', height=400, yaxis={'categoryorder': 'total ascending'})

# Threshold tuning chart
fig_threshold = go.Figure()
fig_threshold.add_trace(go.Scatter(x=thresholds, y=precisions[:-1], name='Precision', line=dict(color=COLORS['secondary'])))
fig_threshold.add_trace(go.Scatter(x=thresholds, y=recalls[:-1], name='Recall', line=dict(color=COLORS['success'])))
fig_threshold.add_vline(x=optimal_threshold, line_dash="dash", line_color=COLORS['danger'], annotation_text=f"Optimal: {optimal_threshold:.2f}")
fig_threshold.add_vline(x=0.5, line_dash="dot", line_color="gray", annotation_text="Default: 0.50")
fig_threshold.update_layout(
    title='Threshold Tuning: Precision vs Recall',
    xaxis_title='Threshold',
    yaxis_title='Score',
    template='plotly_white',
    height=350
)

# Before/After confusion matrices
cm_before = results[best_model_name]['confusion_matrix']
y_pred_after = apply_threshold(y_prob_mitigated, optimal_threshold)
from sklearn.metrics import confusion_matrix as cm_func
cm_after = cm_func(y_test_mitigated, y_pred_after)

fig_cm_before = create_confusion_matrix_chart(cm_before, 'Before Mitigation (Threshold=0.5)')
fig_cm_after = create_confusion_matrix_chart(cm_after, f'After Mitigation (Threshold={optimal_threshold:.2f})')

# Metrics comparison
metrics_before = results[best_model_name]
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
metrics_after = {
    'accuracy': accuracy_score(y_test_mitigated, y_pred_after),
    'precision': precision_score(y_test_mitigated, y_pred_after),
    'recall': recall_score(y_test_mitigated, y_pred_after),
    'f1': f1_score(y_test_mitigated, y_pred_after)
}

# Fairness comparison
fig_gender_mitigated, fig_age_mitigated = create_fairness_charts(subgroup_metrics_mitigated)

mitigation_content = dbc.Container([
    # Section 1: Data Bias Mitigation
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H5("1️⃣ Data Bias Mitigation: SMOTE Class Balancing", className="mb-0"),
                    dbc.Badge("Applied", color="success", className="ms-2")
                ]),
                dbc.CardBody([
                    html.P("SMOTE (Synthetic Minority Over-sampling Technique) generates synthetic samples for the minority class to balance the dataset."),
                    dcc.Graph(figure=fig_class_balance)
                ])
            ])
        ], md=12)
    ], className="mb-4"),
    
    # Section 2: Misclassification Mitigation
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H5("2️⃣ Misclassification Mitigation: Threshold Tuning", className="mb-0"),
                    dbc.Badge("Applied", color="success", className="ms-2")
                ]),
                dbc.CardBody([
                    html.P("Lowering the decision threshold increases recall (fewer missed diagnoses) at the cost of some precision."),
                    dcc.Graph(figure=fig_threshold)
                ])
            ])
        ], md=12)
    ], className="mb-4"),
    
    # Section 3: Explainability
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H5("3️⃣ Explainability: Feature Importance", className="mb-0"),
                    dbc.Badge("Applied", color="success", className="ms-2")
                ]),
                dbc.CardBody([
                    html.P("Feature importance helps clinicians understand which factors drive predictions."),
                    dcc.Graph(figure=fig_importance)
                ])
            ])
        ], md=12)
    ], className="mb-4"),
    
    # Section 4: Before/After Comparison
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("📊 Before vs After Mitigation", className="mb-0")),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col(create_comparison_card("Accuracy", metrics_before['accuracy'], metrics_after['accuracy']), md=3),
                        dbc.Col(create_comparison_card("Precision", metrics_before['precision'], metrics_after['precision']), md=3),
                        dbc.Col(create_comparison_card("Recall", metrics_before['recall'], metrics_after['recall']), md=3),
                        dbc.Col(create_comparison_card("F1 Score", metrics_before['f1'], metrics_after['f1']), md=3),
                    ], className="mb-3"),
                    dbc.Row([
                        dbc.Col(dcc.Graph(figure=fig_cm_before), md=6),
                        dbc.Col(dcc.Graph(figure=fig_cm_after), md=6),
                    ])
                ])
            ])
        ], md=12)
    ], className="mb-4"),
    
    # Section 5: Fairness After Mitigation
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader(html.H5("⚖️ Fairness After Mitigation", className="mb-0")),
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col(dcc.Graph(figure=fig_gender_mitigated), md=6),
                        dbc.Col(dcc.Graph(figure=fig_age_mitigated), md=6),
                    ])
                ])
            ])
        ], md=12)
    ]),
], fluid=True)


# ============== MODEL CARD TAB ==============

model_card_content = dbc.Container([
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H5("📋 Model Card (Post-Mitigation)", className="mb-0 d-inline"),
                    dbc.Button("Download CSV", id="download-model-card-btn", color="primary", size="sm", className="float-end")
                ]),
                dbc.CardBody([
                    dash_table.DataTable(
                        data=model_card_df.to_dict('records'),
                        columns=[{'name': 'Field', 'id': 'Field'}, {'name': 'Value', 'id': 'Value'}],
                        style_header={'backgroundColor': COLORS['primary'], 'color': 'white', 'fontWeight': 'bold'},
                        style_cell={'textAlign': 'left', 'padding': '15px', 'whiteSpace': 'normal', 'height': 'auto', 'maxWidth': '600px'},
                        style_cell_conditional=[{'if': {'column_id': 'Field'}, 'width': '200px', 'fontWeight': 'bold'}],
                        style_data_conditional=[{'if': {'row_index': 'odd'}, 'backgroundColor': COLORS['light']}]
                    )
                ])
            ])
        ], md=12)
    ]),
    dcc.Download(id="download-model-card")
], fluid=True)

# ============== RISK REGISTER TAB ==============

def create_risk_table(df_risk, table_id):
    """Create a styled risk register table."""
    return dash_table.DataTable(
        id=table_id,
        data=df_risk.to_dict('records'),
        columns=[{'name': c, 'id': c} for c in df_risk.columns if c != 'Mitigatable'],
        style_header={'backgroundColor': COLORS['primary'], 'color': 'white', 'fontWeight': 'bold'},
        style_cell={'textAlign': 'left', 'padding': '12px', 'whiteSpace': 'normal', 'height': 'auto'},
        style_cell_conditional=[
            {'if': {'column_id': 'Risk'}, 'width': '160px', 'fontWeight': 'bold'},
            {'if': {'column_id': 'Impact'}, 'width': '70px', 'textAlign': 'center'},
            {'if': {'column_id': 'Likelihood'}, 'width': '90px', 'textAlign': 'center'},
            {'if': {'column_id': 'RPN'}, 'width': '60px', 'textAlign': 'center'},
            {'if': {'column_id': 'RPN%'}, 'width': '70px', 'textAlign': 'center', 'fontWeight': 'bold'},
            {'if': {'column_id': 'Status'}, 'width': '90px', 'textAlign': 'center'},
        ],
        style_data_conditional=[
            {'if': {'row_index': 'odd'}, 'backgroundColor': COLORS['light']},
            {'if': {'filter_query': '{RPN%} >= 60', 'column_id': 'RPN%'}, 'backgroundColor': '#dc3545', 'color': 'white'},
            {'if': {'filter_query': '{RPN%} >= 36 && {RPN%} < 60', 'column_id': 'RPN%'}, 'backgroundColor': '#fd7e14', 'color': 'white'},
            {'if': {'filter_query': '{RPN%} >= 16 && {RPN%} < 36', 'column_id': 'RPN%'}, 'backgroundColor': '#ffc107'},
            {'if': {'filter_query': '{RPN%} < 16', 'column_id': 'RPN%'}, 'backgroundColor': '#28a745', 'color': 'white'},
        ]
    )

# Calculate total RPN reduction
total_rpn_before = risk_register_pre['RPN%'].sum()
total_rpn_after = risk_register_post['RPN%'].sum()
rpn_reduction = total_rpn_before - total_rpn_after

risk_register_content = dbc.Container([
    # Summary cards
    dbc.Row([
        dbc.Col(create_metric_card("Pre-Mitigation Total RPN%", f"{total_rpn_before}%", COLORS['danger']), md=4),
        dbc.Col(create_metric_card("Post-Mitigation Total RPN%", f"{total_rpn_after}%", COLORS['success']), md=4),
        dbc.Col(create_metric_card("Risk Reduction", f"-{rpn_reduction}%", COLORS['secondary']), md=4),
    ], className="mb-4"),
    
    # Pre-mitigation table
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H5("⚠️ Pre-Mitigation Risk Register", className="mb-0 d-inline"),
                    dbc.Badge("Original", color="danger", className="ms-2")
                ]),
                dbc.CardBody([create_risk_table(risk_register_pre, 'risk-table-pre')])
            ])
        ], md=12)
    ], className="mb-4"),
    
    # Post-mitigation table
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.H5("✅ Post-Mitigation Risk Register", className="mb-0 d-inline"),
                    dbc.Badge("After Mitigation", color="success", className="ms-2"),
                    dbc.Button("Download CSV", id="download-risk-btn", color="primary", size="sm", className="float-end")
                ]),
                dbc.CardBody([create_risk_table(risk_register_post, 'risk-table-post')])
            ])
        ], md=12)
    ], className="mb-4"),
    
    # Legend
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Span("Risk Levels (RPN%): ", className="fw-bold me-3"),
                    dbc.Badge("High (≥60%)", color="danger", className="me-2"),
                    dbc.Badge("Medium (36-59%)", style={'backgroundColor': '#fd7e14'}, className="me-2"),
                    dbc.Badge("Low-Medium (16-35%)", color="warning", className="me-2 text-dark"),
                    dbc.Badge("Low (<16%)", color="success"),
                ])
            ], className="mt-2")
        ])
    ]),
    dcc.Download(id="download-risk")
], fluid=True)


# ============== MAIN LAYOUT ==============

app.layout = html.Div([
    header,
    dbc.Container([
        tabs,
        html.Div(id='tab-content')
    ], fluid=True)
])


# ============== CALLBACKS ==============

@callback(
    Output('tab-content', 'children'),
    Input('tabs', 'active_tab')
)
def render_tab(active_tab):
    if active_tab == 'overview':
        return overview_content
    elif active_tab == 'performance':
        return performance_content
    elif active_tab == 'fairness':
        return fairness_content
    elif active_tab == 'mitigation':
        return mitigation_content
    elif active_tab == 'model-card':
        return model_card_content
    elif active_tab == 'risk-register':
        return risk_register_content
    return overview_content


@callback(
    [Output('performance-metrics', 'children'),
     Output('confusion-matrix', 'figure')],
    Input('model-selector', 'value')
)
def update_performance(model_name):
    res = results[model_name]
    
    metrics_row = dbc.Row([
        dbc.Col(create_metric_card("Accuracy", f"{res['accuracy']:.2%}", COLORS['secondary']), md=3),
        dbc.Col(create_metric_card("Precision", f"{res['precision']:.2%}", COLORS['success']), md=3),
        dbc.Col(create_metric_card("Recall", f"{res['recall']:.2%}", COLORS['warning']), md=3),
        dbc.Col(create_metric_card("F1 Score", f"{res['f1']:.2%}", COLORS['danger']), md=3),
    ], className="mb-4")
    
    cm_fig = create_confusion_matrix_chart(res['confusion_matrix'], f'Confusion Matrix - {model_name}')
    
    return metrics_row, cm_fig


@callback(
    Output('download-model-card', 'data'),
    Input('download-model-card-btn', 'n_clicks'),
    prevent_initial_call=True
)
def download_model_card(n_clicks):
    return dcc.send_data_frame(model_card_df.to_csv, "model_card.csv", index=False)


@callback(
    Output('download-risk', 'data'),
    Input('download-risk-btn', 'n_clicks'),
    prevent_initial_call=True
)
def download_risk_register(n_clicks):
    return dcc.send_data_frame(risk_register_post.to_csv, "risk_register_post_mitigation.csv", index=False)


# ============== RUN ==============

server = app.server  # Expose for gunicorn

if __name__ == '__main__':
    app.run(debug=True, port=8050)
