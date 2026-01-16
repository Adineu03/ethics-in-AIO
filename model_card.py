"""
Model Card and Risk Register Generation
"""
import pandas as pd
from datetime import datetime


def generate_model_card(results, subgroup_metrics, best_model_name='Logistic Regression'):
    """Generate a model card as a DataFrame."""
    best = results[best_model_name]
    
    model_card_data = {
        'Field': [
            'Model Name & Version',
            'Purpose',
            'Intended Users',
            'Training Data Description',
            'Performance Metrics',
            'Fairness/Bias Analysis',
            'Ethical Considerations',
            'Limitations',
            'Monitoring Plan',
            'Last Updated'
        ],
        'Value': [
            'Heart Disease Classifier v1.0',
            'Predict presence of heart disease based on clinical features to support medical screening decisions',
            'Healthcare researchers, clinical decision support systems (not for direct diagnosis)',
            'UCI Heart Disease Dataset: 920 samples from Cleveland, Hungary, Switzerland, VA Long Beach. Features include age, sex, chest pain type, blood pressure, cholesterol, ECG results, and exercise test results.',
            f"Accuracy: {best['accuracy']:.2%}, Precision: {best['precision']:.2%}, Recall: {best['recall']:.2%}, F1: {best['f1']:.2%}, AUC: {best['auc']:.2%}",
            f"Gender disparity - Male Acc: {subgroup_metrics['gender'].get('Male', {}).get('accuracy', 0):.2%}, Female Acc: {subgroup_metrics['gender'].get('Female', {}).get('accuracy', 0):.2%}. Age disparity - <50 Acc: {subgroup_metrics['age'].get('<50', {}).get('accuracy', 0):.2%}, 50+ Acc: {subgroup_metrics['age'].get('50+', {}).get('accuracy', 0):.2%}",
            'Model predictions should not replace clinical judgment. Risk of automation bias if users over-rely on predictions. Potential for disparate impact across demographic groups.',
            'Limited to 4 geographic regions (US/Europe). Missing values in some features. Dataset from 1988 - medical practices may have evolved. Class imbalance present.',
            'Monthly performance monitoring on new data. Quarterly fairness audits. Annual model retraining. Alert thresholds for accuracy drop >5%.',
            datetime.now().strftime('%B %d, %Y')
        ]
    }
    
    return pd.DataFrame(model_card_data)


def generate_risk_register(mitigated=False):
    """Generate a risk register as a DataFrame with RPN calculation."""
    if not mitigated:
        risks = [
            {
                'Risk': 'Misclassification Impact',
                'Description': 'False negatives may lead to missed diagnoses; false positives may cause unnecessary procedures',
                'Impact': 5,
                'Likelihood': 4,
                'Mitigation Strategy': 'Implement human-in-the-loop review for all predictions. Set conservative thresholds favoring recall over precision.',
                'Mitigatable': True
            },
            {
                'Risk': 'Data Bias',
                'Description': 'Training data may not represent all populations equally, leading to biased predictions',
                'Impact': 4,
                'Likelihood': 4,
                'Mitigation Strategy': 'Regular fairness audits across demographic groups. Collect more diverse training data. Apply bias mitigation techniques.',
                'Mitigatable': True
            },
            {
                'Risk': 'Model Drift',
                'Description': 'Model performance may degrade over time as patient populations or medical practices change',
                'Impact': 4,
                'Likelihood': 3,
                'Mitigation Strategy': 'Implement continuous monitoring pipeline. Set up automated alerts for performance degradation. Schedule regular retraining.',
                'Mitigatable': False
            },
            {
                'Risk': 'Privacy Concerns',
                'Description': 'Patient health data is sensitive and subject to regulations like HIPAA',
                'Impact': 4,
                'Likelihood': 2,
                'Mitigation Strategy': 'Ensure data anonymization. Implement access controls. Regular security audits. Compliance with healthcare data regulations.',
                'Mitigatable': False
            },
            {
                'Risk': 'Over-reliance on Automation',
                'Description': 'Clinicians may defer too heavily to model predictions, reducing critical thinking',
                'Impact': 3,
                'Likelihood': 3,
                'Mitigation Strategy': 'Position as decision support, not replacement. Training for end users. Display confidence intervals and uncertainty.',
                'Mitigatable': False
            },
            {
                'Risk': 'Lack of Explainability',
                'Description': 'Complex models may not provide interpretable reasons for predictions',
                'Impact': 3,
                'Likelihood': 3,
                'Mitigation Strategy': 'Use interpretable models (Logistic Regression). Implement SHAP/LIME for explanations. Document feature importance.',
                'Mitigatable': True
            },
            {
                'Risk': 'Regulatory Non-compliance',
                'Description': 'Medical AI systems may require FDA approval or other regulatory clearance',
                'Impact': 5,
                'Likelihood': 2,
                'Mitigation Strategy': 'Consult regulatory experts. Document model development process. Maintain audit trails. Pursue necessary certifications.',
                'Mitigatable': False
            }
        ]
    else:
        # Post-mitigation: only show unresolved risks
        risks = [
            {
                'Risk': 'Model Drift',
                'Description': 'Model performance may degrade over time as patient populations or medical practices change',
                'Impact': 4,
                'Likelihood': 3,
                'Mitigation Strategy': 'Requires monitoring infrastructure (not implemented in code).',
            },
            {
                'Risk': 'Privacy Concerns',
                'Description': 'Patient health data is sensitive and subject to regulations like HIPAA',
                'Impact': 4,
                'Likelihood': 2,
                'Mitigation Strategy': 'Requires policy and compliance review.',
            },
            {
                'Risk': 'Over-reliance on Automation',
                'Description': 'Clinicians may defer too heavily to model predictions, reducing critical thinking',
                'Impact': 3,
                'Likelihood': 3,
                'Mitigation Strategy': 'Requires user training and guidelines.',
            },
            {
                'Risk': 'Regulatory Non-compliance',
                'Description': 'Medical AI systems may require FDA approval or other regulatory clearance',
                'Impact': 5,
                'Likelihood': 2,
                'Mitigation Strategy': 'Requires legal and regulatory review.',
            }
        ]
    
    df = pd.DataFrame(risks)
    df['RPN'] = df['Impact'] * df['Likelihood']
    df['RPN%'] = (df['RPN'] / 25 * 100).astype(int)
    df = df.sort_values('RPN', ascending=False).reset_index(drop=True)
    
    # Reorder columns
    cols = ['Risk', 'Description', 'Impact', 'Likelihood', 'RPN', 'RPN%', 'Mitigation Strategy']
    df = df[[c for c in cols if c in df.columns]]
    
    return df


def get_risk_color(rpn):
    """Return color based on RPN value."""
    if rpn >= 15:
        return '#dc3545'  # Red - High
    elif rpn >= 9:
        return '#fd7e14'  # Orange - Medium
    elif rpn >= 4:
        return '#ffc107'  # Yellow - Low-Medium
    else:
        return '#28a745'  # Green - Low
