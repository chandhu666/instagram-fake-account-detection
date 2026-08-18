import os
import json
import joblib
import numpy as np
import pandas as pd

class FakeAccountPredictor:
    def __init__(self, model_dir='model'):
        self.model_path = os.path.join(model_dir, 'fake_account_model.pkl')
        self.scaler_path = os.path.join(model_dir, 'scaler.pkl')
        self.metrics_path = os.path.join(model_dir, 'model_metrics.json')
        
        if not os.path.exists(self.model_path) or not os.path.exists(self.scaler_path):
            raise FileNotFoundError("Model files missing! Please run `python train_model.py` first.")
            
        self.model = joblib.load(self.model_path)
        self.scaler = joblib.load(self.scaler_path)
        
        with open(self.metrics_path, 'r') as f:
            self.metrics = json.load(f)
            
        self.feature_columns = self.metrics.get('feature_columns', [
            'profile_pic', 'nums_length_username', 'fullname_words',
            'nums_length_fullname', 'name_equals_username', 'bio_length',
            'external_url', 'private_account', 'posts_count',
            'followers_count', 'following_count', 'follower_following_ratio',
            'engagement_score'
        ])
        self.feature_importances = {item['feature']: item['importance'] for item in self.metrics.get('feature_importances', [])}

    def prepare_input(self, raw_data):
        """
        Parses raw dict input, computes derived features, and formats correctly.
        """
        profile_pic = int(raw_data.get('profile_pic', 1))
        nums_length_username = float(raw_data.get('nums_length_username', 0.0))
        fullname_words = int(raw_data.get('fullname_words', 2))
        nums_length_fullname = float(raw_data.get('nums_length_fullname', 0.0))
        name_equals_username = int(raw_data.get('name_equals_username', 0))
        bio_length = int(raw_data.get('bio_length', 30))
        external_url = int(raw_data.get('external_url', 0))
        private_account = int(raw_data.get('private_account', 0))
        posts_count = int(raw_data.get('posts_count', 25))
        followers_count = int(raw_data.get('followers_count', 450))
        following_count = int(raw_data.get('following_count', 300))
        
        follower_following_ratio = round(followers_count / (following_count + 1), 4)
        engagement_score = round(
            (posts_count * 0.4 + bio_length * 0.1 + profile_pic * 2.0) / 
            (np.log1p(following_count) + 1.0), 3
        )
        
        feature_dict = {
            'profile_pic': profile_pic,
            'nums_length_username': nums_length_username,
            'fullname_words': fullname_words,
            'nums_length_fullname': nums_length_fullname,
            'name_equals_username': name_equals_username,
            'bio_length': bio_length,
            'external_url': external_url,
            'private_account': private_account,
            'posts_count': posts_count,
            'followers_count': followers_count,
            'following_count': following_count,
            'follower_following_ratio': follower_following_ratio,
            'engagement_score': engagement_score
        }
        
        df_row = pd.DataFrame([feature_dict])[self.feature_columns]
        return df_row, feature_dict

    def explain_prediction(self, feature_dict, fake_prob):
        """
        Explainable AI (XAI): Computes key behavioral factors influencing prediction score.
        """
        explanations = []
        
        # 1. Follower to Following Ratio
        ff_ratio = feature_dict['follower_following_ratio']
        if ff_ratio < 0.15:
            explanations.append({
                'factor': 'High Following to Follower Ratio',
                'impact': 'Suspicious',
                'description': f'User follows significantly more accounts than followers (ratio: {ff_ratio:.2f}). Typical mass-following bot signature.',
                'weight': 0.25
            })
        elif ff_ratio > 1.5:
            explanations.append({
                'factor': 'Healthy Follower Ratio',
                'impact': 'Authentic',
                'description': f'User has a strong follower-to-following ratio ({ff_ratio:.2f}).',
                'weight': -0.20
            })
            
        # 2. Profile Picture
        if feature_dict['profile_pic'] == 0:
            explanations.append({
                'factor': 'Missing Profile Picture',
                'impact': 'Suspicious',
                'description': 'Account lacks an avatar picture, common in automated spam bots.',
                'weight': 0.20
            })
        else:
            explanations.append({
                'factor': 'Profile Picture Present',
                'impact': 'Authentic',
                'description': 'Valid avatar picture detected.',
                'weight': -0.10
            })
            
        # 3. Numeric Username Density
        num_user_ratio = feature_dict['nums_length_username']
        if num_user_ratio > 0.35:
            explanations.append({
                'factor': 'High Numerical Username Density',
                'impact': 'Suspicious',
                'description': f'{int(num_user_ratio*100)}% of characters in username are numbers (auto-generated handle indicator).',
                'weight': 0.18
            })
            
        # 4. Bio & External URL
        if feature_dict['bio_length'] < 5:
            explanations.append({
                'factor': 'Empty/Minimal Bio',
                'impact': 'Suspicious',
                'description': 'Account bio is empty or near zero length.',
                'weight': 0.12
            })
        if feature_dict['external_url'] == 1 and feature_dict['posts_count'] < 3:
            explanations.append({
                'factor': 'External Link with Low Activity',
                'impact': 'Suspicious',
                'description': 'Has external website link but almost zero post activity (phishing/spam link pattern).',
                'weight': 0.18
            })
            
        # 5. Low Post Activity
        if feature_dict['posts_count'] == 0:
            explanations.append({
                'factor': 'Zero Posts Published',
                'impact': 'Suspicious',
                'description': 'Account has 0 published posts.',
                'weight': 0.15
            })
            
        # Sort by weight magnitude
        explanations.sort(key=lambda x: abs(x['weight']), reverse=True)
        return explanations

    def predict_single(self, raw_data):
        df_row, feature_dict = self.prepare_input(raw_data)
        scaled_row = self.scaler.transform(df_row)
        
        fake_probability = float(self.model.predict_proba(scaled_row)[0][1])
        real_probability = float(1.0 - fake_probability)
        prediction_label = int(fake_probability >= 0.50)
        
        # Risk Classification
        if fake_probability >= 0.75:
            risk_level = 'HIGH RISK (FAKE BOT)'
            risk_color = 'danger'
        elif fake_probability >= 0.45:
            risk_level = 'MODERATE RISK (SUSPICIOUS)'
            risk_color = 'warning'
        else:
            risk_level = 'LOW RISK (GENUINE USER)'
            risk_color = 'success'
            
        explanations = self.explain_prediction(feature_dict, fake_probability)
        
        return {
            'prediction': 'Fake Account' if prediction_label == 1 else 'Genuine Account',
            'is_fake': prediction_label,
            'fake_probability': round(fake_probability * 100, 2),
            'real_probability': round(real_probability * 100, 2),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'feature_dict': feature_dict,
            'explanations': explanations
        }

    def predict_batch(self, df_input):
        # Fill missing columns if any
        df = df_input.copy()
        for col in self.feature_columns:
            if col not in df.columns:
                if col == 'follower_following_ratio':
                    followers = df['followers_count'] if 'followers_count' in df.columns else 100
                    following = df['following_count'] if 'following_count' in df.columns else 100
                    df[col] = followers / (following + 1)
                elif col == 'engagement_score':
                    posts = df['posts_count'] if 'posts_count' in df.columns else 10
                    bio = df['bio_length'] if 'bio_length' in df.columns else 20
                    pic = df['profile_pic'] if 'profile_pic' in df.columns else 1
                    following = df['following_count'] if 'following_count' in df.columns else 100
                    df[col] = (posts * 0.4 + bio * 0.1 + pic * 2.0) / (np.log1p(following) + 1.0)
                else:
                    df[col] = 0
                    
        X_batch = df[self.feature_columns]
        X_scaled = self.scaler.transform(X_batch)
        
        fake_probs = self.model.predict_proba(X_scaled)[:, 1]
        preds = (fake_probs >= 0.50).astype(int)
        
        df_result = df.copy()
        df_result['fake_probability_%'] = np.round(fake_probs * 100, 2)
        df_result['prediction'] = np.where(preds == 1, 'Fake Account', 'Genuine Account')
        df_result['risk_level'] = np.where(fake_probs >= 0.75, 'HIGH', np.where(fake_probs >= 0.45, 'MODERATE', 'LOW'))
        
        fake_count = int(np.sum(preds == 1))
        genuine_count = int(np.sum(preds == 0))
        total_count = len(preds)
        
        summary = {
            'total': total_count,
            'fake_count': fake_count,
            'genuine_count': genuine_count,
            'fake_percentage': round((fake_count / total_count) * 100, 2) if total_count > 0 else 0
        }
        
        return df_result, summary
