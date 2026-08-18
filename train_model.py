import os
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

def generate_synthetic_instagram_dataset(n_samples=2500, random_state=42):
    """
    Generates a realistic synthetic dataset for Instagram Fake Account Detection.
    Features mirror actual Instagram bot vs genuine user behaviors.
    """
    np.random.seed(random_state)
    
    # 50% Genuine (0), 50% Fake/Bot (1)
    n_genuine = n_samples // 2
    n_fake = n_samples - n_genuine
    
    # --- Genuine Accounts ---
    gen_profile_pic = np.random.choice([1, 0], size=n_genuine, p=[0.96, 0.04])
    gen_nums_username = np.random.beta(a=0.5, b=5.0, size=n_genuine) * 0.4 # mostly low digit ratio
    gen_fullname_words = np.random.choice([1, 2, 3, 4], size=n_genuine, p=[0.15, 0.60, 0.20, 0.05])
    gen_nums_fullname = np.random.beta(a=0.2, b=8.0, size=n_genuine) * 0.2
    gen_name_eq_user = np.random.choice([0, 1], size=n_genuine, p=[0.88, 0.12])
    gen_bio_length = np.random.poisson(lam=45, size=n_genuine).clip(0, 150)
    gen_external_url = np.random.choice([1, 0], size=n_genuine, p=[0.45, 0.55])
    gen_private = np.random.choice([1, 0], size=n_genuine, p=[0.40, 0.60])
    gen_posts = np.random.negative_binomial(n=5, p=0.03, size=n_genuine).clip(5, 1200)
    gen_followers = np.random.negative_binomial(n=2, p=0.002, size=n_genuine).clip(50, 15000)
    gen_following = np.random.negative_binomial(n=4, p=0.01, size=n_genuine).clip(30, 3000)
    
    # --- Fake / Bot Accounts ---
    fake_profile_pic = np.random.choice([0, 1], size=n_fake, p=[0.65, 0.35]) # often missing
    fake_nums_username = np.random.beta(a=3.0, b=2.0, size=n_fake) * 0.8 # high numeric ratio
    fake_fullname_words = np.random.choice([0, 1, 2, 3], size=n_fake, p=[0.35, 0.45, 0.15, 0.05])
    fake_nums_fullname = np.random.beta(a=2.0, b=3.0, size=n_fake) * 0.6
    fake_name_eq_user = np.random.choice([1, 0], size=n_fake, p=[0.40, 0.60])
    fake_bio_length = np.random.poisson(lam=8, size=n_fake).clip(0, 150) # empty or short bios
    fake_external_url = np.random.choice([1, 0], size=n_fake, p=[0.70, 0.30]) # spam links
    fake_private = np.random.choice([0, 1], size=n_fake, p=[0.85, 0.15]) # mostly public to spam
    fake_posts = np.random.poisson(lam=3, size=n_fake).clip(0, 45) # low posts
    fake_followers = np.random.exponential(scale=150, size=n_fake).astype(int).clip(0, 1200)
    fake_following = np.random.negative_binomial(n=3, p=0.0015, size=n_fake).clip(200, 7500) # mass following
    
    # Combine feature vectors
    profile_pic = np.concatenate([gen_profile_pic, fake_profile_pic])
    nums_username = np.concatenate([gen_nums_username, fake_nums_username])
    fullname_words = np.concatenate([gen_fullname_words, fake_fullname_words])
    nums_fullname = np.concatenate([gen_nums_fullname, fake_nums_fullname])
    name_eq_user = np.concatenate([gen_name_eq_user, fake_name_eq_user])
    bio_length = np.concatenate([gen_bio_length, fake_bio_length])
    external_url = np.concatenate([gen_external_url, fake_external_url])
    private_acc = np.concatenate([gen_private, fake_private])
    posts_count = np.concatenate([gen_posts, fake_posts])
    followers_count = np.concatenate([gen_followers, fake_followers])
    following_count = np.concatenate([gen_following, fake_following])
    
    is_fake = np.concatenate([np.zeros(n_genuine), np.ones(n_fake)])
    
    df = pd.DataFrame({
        'profile_pic': profile_pic,
        'nums_length_username': np.round(nums_username, 3),
        'fullname_words': fullname_words,
        'nums_length_fullname': np.round(nums_fullname, 3),
        'name_equals_username': name_eq_user,
        'bio_length': bio_length,
        'external_url': external_url,
        'private_account': private_acc,
        'posts_count': posts_count,
        'followers_count': followers_count,
        'following_count': following_count,
        'is_fake': is_fake.astype(int)
    })
    
    # Engineer Derived Features
    df['follower_following_ratio'] = np.round(df['followers_count'] / (df['following_count'] + 1), 4)
    df['engagement_score'] = np.round(
        (df['posts_count'] * 0.4 + df['bio_length'] * 0.1 + df['profile_pic'] * 2.0) / 
        (np.log1p(df['following_count']) + 1.0), 3
    )
    
    # Shuffle dataset
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return df

def train_and_evaluate():
    print("[+] Starting Instagram Fake Account Detection ML Training Pipeline...")
    
    # 1. Generate Dataset
    df = generate_synthetic_instagram_dataset(n_samples=3000, random_state=42)
    
    feature_columns = [
        'profile_pic', 'nums_length_username', 'fullname_words',
        'nums_length_fullname', 'name_equals_username', 'bio_length',
        'external_url', 'private_account', 'posts_count',
        'followers_count', 'following_count', 'follower_following_ratio',
        'engagement_score'
    ]
    
    X = df[feature_columns]
    y = df['is_fake']
    
    # Save a sample dataset CSV for testing & demo purposes
    sample_df = df.drop(columns=['is_fake']).head(50)
    os.makedirs('data', exist_ok=True)
    sample_df.to_csv('data/sample_test_accounts.csv', index=False)
    print("[+] Created sample batch CSV dataset at data/sample_test_accounts.csv")
    
    # 2. Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Model Comparisons (Random Forest & Gradient Boosting)
    rf_clf = RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_split=4, random_state=42)
    gb_clf = GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=5, random_state=42)
    
    rf_clf.fit(X_train_scaled, y_train)
    gb_clf.fit(X_train_scaled, y_train)
    
    rf_preds = rf_clf.predict(X_test_scaled)
    rf_probs = rf_clf.predict_proba(X_test_scaled)[:, 1]
    
    gb_preds = gb_clf.predict(X_test_scaled)
    gb_probs = gb_clf.predict_proba(X_test_scaled)[:, 1]
    
    rf_acc = accuracy_score(y_test, rf_preds)
    gb_acc = accuracy_score(y_test, gb_preds)
    
    print(f"[RF] Random Forest Accuracy: {rf_acc:.4f}")
    print(f"[GB] Gradient Boosting Accuracy: {gb_acc:.4f}")
    
    # Select best model (Random Forest)
    best_model = rf_clf if rf_acc >= gb_acc else gb_clf
    best_preds = rf_preds if rf_acc >= gb_acc else gb_preds
    best_probs = rf_probs if rf_acc >= gb_acc else gb_probs
    model_name = "RandomForestClassifier" if rf_acc >= gb_acc else "GradientBoostingClassifier"
    
    # Metrics calculation
    acc = accuracy_score(y_test, best_preds)
    prec = precision_score(y_test, best_preds)
    rec = recall_score(y_test, best_preds)
    f1 = f1_score(y_test, best_preds)
    roc_auc = roc_auc_score(y_test, best_probs)
    cm = confusion_matrix(y_test, best_preds).tolist()
    
    # ROC Curve points
    fpr, tpr, thresholds = roc_curve(y_test, best_probs)
    # Subsample ROC points for concise JSON storage
    indices = np.linspace(0, len(fpr) - 1, 25).astype(int)
    roc_points = [{'fpr': float(np.round(fpr[i], 4)), 'tpr': float(np.round(tpr[i], 4))} for i in indices]
    
    # Feature Importances
    importances = best_model.feature_importances_
    feat_importance_list = sorted(
        [{'feature': col, 'importance': float(np.round(imp, 4))} for col, imp in zip(feature_columns, importances)],
        key=lambda x: x['importance'],
        reverse=True
    )
    
    print("\n--- Model Metrics Summary ---")
    print(f"Selected Model : {model_name}")
    print(f"Accuracy       : {acc*100:.2f}%")
    print(f"Precision      : {prec*100:.2f}%")
    print(f"Recall         : {rec*100:.2f}%")
    print(f"F1 Score       : {f1*100:.2f}%")
    print(f"ROC-AUC Score  : {roc_auc:.4f}")
    print(f"Confusion Matrix: {cm}")
    
    # 5. Export Model Artifacts
    os.makedirs('model', exist_ok=True)
    joblib.dump(best_model, 'model/fake_account_model.pkl')
    joblib.dump(scaler, 'model/scaler.pkl')
    
    metrics_payload = {
        'model_name': model_name,
        'accuracy': float(np.round(acc, 4)),
        'precision': float(np.round(prec, 4)),
        'recall': float(np.round(rec, 4)),
        'f1_score': float(np.round(f1, 4)),
        'roc_auc': float(np.round(roc_auc, 4)),
        'confusion_matrix': cm,
        'roc_curve': roc_points,
        'feature_importances': feat_importance_list,
        'feature_columns': feature_columns,
        'total_training_samples': len(df)
    }
    
    with open('model/model_metrics.json', 'w') as f:
        json.dump(metrics_payload, f, indent=2)
        
    print("[+] Model artifacts successfully saved to model/")

if __name__ == '__main__':
    train_and_evaluate()
