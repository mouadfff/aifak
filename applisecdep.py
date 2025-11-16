import cv2
import numpy as np
from collections import defaultdict
from scipy import signal, fftpack
from scipy.ndimage import gaussian_filter
from sklearn.cluster import DBSCAN
import json
from datetime import datetime

class AdvancedDeepfakeDetector:
    """
    Advanced Deepfake Detection System
    Analyzes: eye blinking, lip sync, temporal consistency, lighting quality, pixel manipulation
    """
    
    def __init__(self):
        # Load Haar Cascades for face and eye detection
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        
        # Analysis data
        self.analysis_data = {
            'blink_detection': [],
            'face_tracking': [],
            'optical_flow': [],
            'frequency_analysis': [],
            'compression_artifacts': [],
            'color_consistency': [],
            'noise_patterns': [],
            'edge_coherence': [],
            'gan_fingerprints': []
        }
        
        self.previous_frame = None
        self.previous_faces = []
        self.frame_count = 0
        self.blink_counter = 0
        self.eye_closed_frames = 0
        
    def analyze_video(self, video_path):
        """
        Analyze complete video
        """
        print(f"🎬 Starting video analysis: {video_path}")
        print("=" * 70)
        
        # Try to open video with different methods
        cap = None
        
        # Attempt 1: Normal OpenCV
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            # Attempt 2: Different backend
            print("⚠️  First attempt failed, trying alternative backend...")
            cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        
        if not cap.isOpened():
            # Attempt 3: CAP_ANY
            print("⚠️  Second attempt failed, trying CAP_ANY...")
            cap = cv2.VideoCapture(video_path, cv2.CAP_ANY)
        
        if not cap.isOpened():
            return {
                "error": "Failed to open video file",
                "details": [
                    "❌ File may be corrupted or incomplete",
                    "❌ Unsupported format",
                    "💡 Try converting video to MP4 with H.264 codec",
                    "💡 Make sure the video is not open in another program",
                    "💡 Use HandBrake or FFmpeg to re-encode the video"
                ]
            }
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # If info is incorrect, calculate manually
        if fps == 0 or total_frames == 0:
            print("⚠️  Video info incorrect, will calculate manually...")
            fps = 30  # Default
            total_frames = 0
            duration = 0
        else:
            duration = total_frames / fps if fps > 0 else 0
        
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"📊 Video Information:")
        print(f"   - Resolution: {width}x{height}")
        print(f"   - Frames: {total_frames if total_frames > 0 else 'Will calculate'}")
        print(f"   - FPS: {fps:.2f}")
        print(f"   - Duration: {duration:.2f} seconds" if duration > 0 else "   - Duration: Will calculate")
        print("=" * 70)
        print("🔍 Performing deep analysis...")
        
        anomaly_timestamps = []
        actual_frames_processed = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            actual_frames_processed += 1
            self.frame_count += 1
            current_time = self.frame_count / fps
            
            # Comprehensive analysis
            try:
                frame_analysis = self._analyze_frame_comprehensive(frame, current_time)
                
                # Collect data
                if frame_analysis:
                    for key in self.analysis_data:
                        if key in frame_analysis:
                            self.analysis_data[key].append(frame_analysis[key])
                    
                    # Detect anomalies
                    if frame_analysis.get('anomaly_detected', False):
                        anomaly_timestamps.append({
                            'time': current_time,
                            'type': frame_analysis.get('anomaly_type', 'unknown'),
                            'severity': frame_analysis.get('severity', 0),
                            'description': frame_analysis.get('description', '')
                        })
            except Exception as e:
                print(f"   ⚠️  Warning: Error analyzing frame {self.frame_count}: {str(e)}")
                continue
            
            # Show progress
            if total_frames > 0:
                if self.frame_count % 30 == 0:
                    progress = (self.frame_count / total_frames) * 100
                    print(f"   ⏳ Progress: {progress:.1f}% - Frame {self.frame_count}/{total_frames}")
            else:
                if self.frame_count % 30 == 0:
                    print(f"   ⏳ Processing... Frame {self.frame_count}")
        
        cap.release()
        
        # Calculate actual duration if not available
        if duration == 0:
            duration = actual_frames_processed / fps
            total_frames = actual_frames_processed
        
        print("=" * 70)
        print("📈 Calculating final results...")
        
        # Final analysis
        final_results = self._calculate_final_scores()
        final_results['video_info'] = {
            'duration': duration,
            'fps': fps,
            'total_frames': total_frames,
            'resolution': f"{width}x{height}"
        }
        final_results['anomalies'] = anomaly_timestamps
        final_results['blink_rate_analysis'] = self._analyze_blink_rate(fps, duration)
        final_results['summary'] = self._generate_summary(final_results, anomaly_timestamps)
        
        return final_results
    
    def _analyze_frame_comprehensive(self, frame, timestamp):
        """
        Comprehensive analysis of each frame
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        analysis = {
            'timestamp': timestamp,
            'anomaly_detected': False
        }
        
        # 1. Face and eye detection
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            # Take largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face
            
            face_roi = gray[y:y+h, x:x+w]
            face_roi_color = frame[y:y+h, x:x+w]
            
            # Eye blink analysis
            blink_score = self._detect_eye_blink(face_roi, (x, y, w, h))
            analysis['blink_detection'] = blink_score
            
            # Face tracking
            tracking_score = self._track_face_movement(face, gray)
            analysis['face_tracking'] = tracking_score
            
            if tracking_score < 0.3:
                analysis['anomaly_detected'] = True
                analysis['anomaly_type'] = 'unnatural_face_movement'
                analysis['severity'] = 1 - tracking_score
                analysis['description'] = 'Unnatural face movement'
            
            # Face lighting analysis
            lighting_score = self._analyze_face_lighting(face_roi_color)
            if lighting_score < 0.4:
                analysis['anomaly_detected'] = True
                analysis['anomaly_type'] = 'lighting_inconsistency'
                analysis['severity'] = 1 - lighting_score
                analysis['description'] = 'Inconsistent lighting on face'
        
        # 2. Optical flow analysis
        if self.previous_frame is not None:
            flow_score = self._analyze_optical_flow(self.previous_frame, gray)
            analysis['optical_flow'] = flow_score
            
            if flow_score < 0.4:
                analysis['anomaly_detected'] = True
                analysis['anomaly_type'] = 'optical_flow_anomaly'
                analysis['severity'] = 1 - flow_score
                analysis['description'] = 'Optical flow anomaly'
        
        # 3. Frequency analysis (GAN Fingerprints)
        freq_score = self._analyze_frequency_domain(frame)
        analysis['frequency_analysis'] = freq_score
        
        if freq_score > 0.75:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'gan_artifacts'
            analysis['severity'] = freq_score
            analysis['description'] = 'AI generation artifacts (GAN)'
        
        # 4. Compression artifacts detection
        compression_score = self._detect_compression_artifacts(frame)
        analysis['compression_artifacts'] = compression_score
        
        if compression_score > 0.8:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'compression_tampering'
            analysis['severity'] = compression_score
            analysis['description'] = 'Abnormal compression artifacts (possible tampering)'
        
        # 5. Color consistency analysis
        color_score = self._analyze_color_consistency(frame)
        analysis['color_consistency'] = color_score
        
        # 6. Noise pattern analysis
        noise_score = self._analyze_noise_patterns(gray)
        analysis['noise_patterns'] = noise_score
        
        if noise_score < 0.3:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'synthetic_noise'
            analysis['severity'] = 1 - noise_score
            analysis['description'] = 'Synthetic noise pattern'
        
        # 7. Edge coherence analysis
        edge_score = self._analyze_edge_coherence(gray)
        analysis['edge_coherence'] = edge_score
        
        # 8. GAN fingerprints detection
        gan_score = self._detect_gan_fingerprints(frame)
        analysis['gan_fingerprints'] = gan_score
        
        if gan_score > 0.7:
            analysis['anomaly_detected'] = True
            analysis['anomaly_type'] = 'gan_generation'
            analysis['severity'] = gan_score
            analysis['description'] = 'GAN network fingerprints detected'
        
        self.previous_frame = gray.copy()
        
        return analysis
    
    def _detect_eye_blink(self, face_roi, face_coords):
        """
        Detect eye blinks using Haar Cascade
        """
        eyes = self.eye_cascade.detectMultiScale(face_roi, 1.1, 5)
        
        eye_ratio = len(eyes) / 2.0  # Expect 2 eyes
        
        if len(eyes) < 2:
            self.eye_closed_frames += 1
            if self.eye_closed_frames >= 2 and self.eye_closed_frames <= 5:
                self.blink_counter += 1
        else:
            self.eye_closed_frames = 0
        
        # Analyze eye sizes
        if len(eyes) >= 2:
            eye_sizes = [w * h for (ex, ey, w, h) in eyes]
            avg_size = np.mean(eye_sizes)
            normalized_size = min(1.0, avg_size / (face_coords[2] * face_coords[3] * 0.05))
            return normalized_size
        
        return 0.5 if len(eyes) == 0 else 0.8
    
    def _track_face_movement(self, current_face, gray_frame):
        """
        Track face movement between frames
        """
        if not self.previous_faces:
            self.previous_faces.append(current_face)
            return 1.0
        
        prev_face = self.previous_faces[-1]
        
        # Calculate movement
        dx = abs(current_face[0] - prev_face[0])
        dy = abs(current_face[1] - prev_face[1])
        dw = abs(current_face[2] - prev_face[2])
        dh = abs(current_face[3] - prev_face[3])
        
        # Natural movement should be smooth
        total_change = (dx + dy + dw + dh) / (prev_face[2] + prev_face[3])
        
        # Excessive movement or jumps = suspicious
        smoothness = 1.0 / (1.0 + total_change * 10)
        
        self.previous_faces.append(current_face)
        if len(self.previous_faces) > 10:
            self.previous_faces.pop(0)
        
        return smoothness
    
    def _analyze_optical_flow(self, prev_gray, curr_gray):
        """
        Analyze optical flow to detect unnatural motion
        """
        # Calculate optical flow
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None,
            0.5, 3, 15, 3, 5, 1.2, 0
        )
        
        # Calculate motion magnitude
        magnitude = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)
        
        # Natural flow should be consistent
        std_mag = np.std(magnitude)
        mean_mag = np.mean(magnitude)
        
        # Variance ratio
        consistency = 1.0 - min(1.0, std_mag / (mean_mag + 1e-6))
        
        return consistency
    
    def _analyze_frequency_domain(self, frame):
        """
        Analyze frequency domain to detect GAN artifacts
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # 2D Fourier transform
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude = np.abs(f_shift)
        
        # GANs often leave fingerprints in high frequencies
        h, w = magnitude.shape
        center_h, center_w = h // 2, w // 2
        
        # Analyze high frequencies
        radius = min(h, w) // 4
        y, x = np.ogrid[:h, :w]
        mask = (x - center_w)**2 + (y - center_h)**2 > radius**2
        
        high_freq_energy = np.sum(magnitude[mask])
        total_energy = np.sum(magnitude)
        
        high_freq_ratio = high_freq_energy / (total_energy + 1e-6)
        
        return high_freq_ratio
    
    def _detect_compression_artifacts(self, frame):
        """
        Detect abnormal compression artifacts
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Divide into 8x8 blocks (JPEG block size)
        h, w = gray.shape
        block_size = 8
        
        artifact_scores = []
        
        for i in range(0, h - block_size, block_size):
            for j in range(0, w - block_size, block_size):
                block = gray[i:i+block_size, j:j+block_size]
                
                # Calculate DCT
                dct = cv2.dct(np.float32(block))
                
                # Compression artifacts appear in DCT coefficients
                high_freq = dct[4:, 4:]
                artifact_score = np.sum(np.abs(high_freq)) / (block_size * block_size)
                artifact_scores.append(artifact_score)
        
        # Variance in artifacts indicates tampering
        if artifact_scores:
            std_artifacts = np.std(artifact_scores)
            mean_artifacts = np.mean(artifact_scores)
            variability = std_artifacts / (mean_artifacts + 1e-6)
            return min(1.0, variability)
        
        return 0.5
    
    def _analyze_color_consistency(self, frame):
        """
        Analyze color consistency
        """
        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Analyze each channel
        h_std = np.std(hsv[:, :, 0])
        s_std = np.std(hsv[:, :, 1])
        v_std = np.std(hsv[:, :, 2])
        
        # Natural colors have certain distribution
        h_score = 1.0 - min(1.0, h_std / 90.0)
        s_score = 1.0 - min(1.0, s_std / 128.0)
        v_score = 1.0 - min(1.0, v_std / 128.0)
        
        return (h_score + s_score + v_score) / 3.0
    
    def _analyze_noise_patterns(self, gray):
        """
        Analyze noise patterns
        """
        # Apply Gaussian filter
        blurred = gaussian_filter(gray, sigma=1)
        noise = gray.astype(float) - blurred
        
        # Natural noise has Gaussian distribution
        noise_std = np.std(noise)
        noise_mean = np.mean(noise)
        
        # Calculate Kurtosis (to check distribution)
        if noise_std > 0:
            normalized_noise = (noise - noise_mean) / noise_std
            kurtosis = np.mean(normalized_noise**4) - 3
            
            # Kurtosis close to 0 = normal distribution
            naturalness = 1.0 / (1.0 + abs(kurtosis))
            return naturalness
        
        return 0.5
    
    def _analyze_edge_coherence(self, gray):
        """
        Analyze edge coherence
        """
        # Edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Analyze edge continuity
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)
        eroded = cv2.erode(dilated, kernel, iterations=1)
        
        # Coherent edges remain after dilation and erosion
        coherence = np.sum(eroded) / (np.sum(edges) + 1e-6)
        
        return coherence
    
    def _detect_gan_fingerprints(self, frame):
        """
        Detect GAN network fingerprints
        """
        # GANs leave repetitive patterns
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Analyze self-similarity
        patches = []
        patch_size = 32
        h, w = gray.shape
        
        for i in range(0, h - patch_size, patch_size):
            for j in range(0, w - patch_size, patch_size):
                patch = gray[i:i+patch_size, j:j+patch_size]
                patches.append(patch.flatten())
        
        if len(patches) > 10:
            patches = np.array(patches)
            
            # Calculate similarity between patches
            from sklearn.metrics.pairwise import cosine_similarity
            similarities = cosine_similarity(patches)
            
            # GANs produce abnormally similar patches
            avg_similarity = np.mean(similarities[np.triu_indices_from(similarities, k=1)])
            
            return avg_similarity
        
        return 0.5
    
    def _analyze_face_lighting(self, face_roi):
        """
        Analyze lighting on face
        """
        # Analyze color gradient
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Calculate gradient
        grad_x = cv2.Sobel(gray_face, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_face, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Natural lighting gives smooth gradients
        smoothness = 1.0 - min(1.0, np.std(gradient_magnitude) / 50.0)
        
        return smoothness
    
    def _analyze_blink_rate(self, fps, duration):
        """
        Analyze blink rate
        """
        if duration > 0:
            blinks_per_minute = (self.blink_counter / duration) * 60
            
            # Normal rate: 15-20 blinks per minute
            if blinks_per_minute < 10:
                return {
                    'rate': blinks_per_minute,
                    'status': 'Abnormal - Too low',
                    'suspicion': 'High'
                }
            elif blinks_per_minute > 30:
                return {
                    'rate': blinks_per_minute,
                    'status': 'Abnormal - Too high',
                    'suspicion': 'Medium'
                }
            else:
                return {
                    'rate': blinks_per_minute,
                    'status': 'Normal',
                    'suspicion': 'Low'
                }
        
        return {'rate': 0, 'status': 'Undefined', 'suspicion': 'Unknown'}
    
    def _calculate_final_scores(self):
        """
        Calculate final results
        """
        results = {
            'authenticity_score': 0,
            'deepfake_probability': 0,
            'confidence': 0,
            'detailed_analysis': {}
        }
        
        scores = {}
        
        # Calculate average for each metric
        for key, values in self.analysis_data.items():
            if values and len(values) > 0:
                scores[key] = np.mean(values)
        
        # Updated weights
        weights = {
            'blink_detection': 0.12,
            'face_tracking': 0.10,
            'optical_flow': 0.12,
            'frequency_analysis': 0.15,
            'compression_artifacts': 0.12,
            'color_consistency': 0.10,
            'noise_patterns': 0.10,
            'edge_coherence': 0.09,
            'gan_fingerprints': 0.10
        }
        
        weighted_score = 0
        total_weight = 0
        
        for key, weight in weights.items():
            if key in scores:
                # Some metrics are inverse (higher value = worse)
                if key in ['frequency_analysis', 'compression_artifacts', 'gan_fingerprints']:
                    weighted_score += (1 - scores[key]) * weight
                else:
                    weighted_score += scores[key] * weight
                total_weight += weight
        
        authenticity = (weighted_score / total_weight) * 100 if total_weight > 0 else 50
        
        results['authenticity_score'] = round(authenticity, 2)
        results['deepfake_probability'] = round(100 - authenticity, 2)
        results['confidence'] = round(min(98, total_weight * 100), 2)
        results['detailed_analysis'] = {
            key: round(value * 100, 2) for key, value in scores.items()
        }
        
        return results
    
    def _generate_summary(self, results, anomalies):
        """
        Generate comprehensive summary
        """
        summary = {
            'verdict': '',
            'key_findings': [],
            'suspicious_moments': [],
            'technical_details': [],
            'recommendations': []
        }
        
        prob = results['deepfake_probability']
        
        # Verdict
        if prob < 15:
            summary['verdict'] = '✅ Video is HIGHLY AUTHENTIC'
        elif prob < 30:
            summary['verdict'] = '✅ Video appears AUTHENTIC'
        elif prob < 50:
            summary['verdict'] = '⚠️ Video contains some SUSPICIOUS signs'
        elif prob < 70:
            summary['verdict'] = '🚨 HIGH probability video is FAKE'
        else:
            summary['verdict'] = '🚨🚨 Video is VERY LIKELY FAKE'
        
        # Key findings
        analysis = results['detailed_analysis']
        
        if 'frequency_analysis' in analysis and analysis['frequency_analysis'] > 75:
            summary['key_findings'].append(
                f"🚨 AI generation fingerprints detected ({analysis['frequency_analysis']:.1f}%)"
            )
        
        if 'gan_fingerprints' in analysis and analysis['gan_fingerprints'] > 70:
            summary['key_findings'].append(
                f"🚨 GAN network artifacts found ({analysis['gan_fingerprints']:.1f}%)"
            )
        
        if 'compression_artifacts' in analysis and analysis['compression_artifacts'] > 80:
            summary['key_findings'].append(
                f"⚠️ Compression tampering detected ({analysis['compression_artifacts']:.1f}%)"
            )
        
        if 'optical_flow' in analysis and analysis['optical_flow'] < 40:
            summary['key_findings'].append(
                f"⚠️ Unnatural motion in video ({analysis['optical_flow']:.1f}%)"
            )
        
        if 'noise_patterns' in analysis and analysis['noise_patterns'] < 30:
            summary['key_findings'].append(
                f"⚠️ Synthetic noise pattern ({analysis['noise_patterns']:.1f}%)"
            )
        
        # Blink info
        if 'blink_rate_analysis' in results:
            blink_info = results['blink_rate_analysis']
            if blink_info['suspicion'] in ['High', 'Medium']:
                summary['key_findings'].append(
                    f"⚠️ Eye blink rate {blink_info['status']} ({blink_info['rate']:.1f} blinks/min)"
                )
        
        # Suspicious moments
        high_severity = sorted(
            [a for a in anomalies if a['severity'] > 0.6],
            key=lambda x: x['severity'],
            reverse=True
        )[:10]
        
        summary['suspicious_moments'] = [
            {
                'time': f"{a['time']:.2f}s",
                'issue': a['description'],
                'severity': f"{a['severity']*100:.1f}%"
            }
            for a in high_severity
        ]
        
        # Technical details
        summary['technical_details'].append(
            f"Analyzed {len(self.analysis_data.get('optical_flow', []))} frames"
        )
        summary['technical_details'].append(
            f"Detected {len([a for a in anomalies if a['severity'] > 0.5])} high-severity anomalies"
        )
        
        # Recommendations
        if prob > 70:
            summary['recommendations'].append("🚨 DO NOT trust this video content")
            summary['recommendations'].append("🔍 Verify the original source")
            summary['recommendations'].append("⚠️ May be created with Deepfake technology")
        elif prob > 50:
            summary['recommendations'].append("⚠️ Be cautious about this video content")
            summary['recommendations'].append("🔍 Double-check the source is recommended")
        elif prob > 30:
            summary['recommendations'].append("ℹ️ May contain some editing")
        else:
            summary['recommendations'].append("✅ Video appears authentic")
        
        return summary


def print_analysis_report(results):
    """
    Print detailed analysis report
    """
    print("\n" + "="*70)
    print("📊 COMPREHENSIVE VIDEO ANALYSIS REPORT")
    print("="*70)
    
    # Main result
    print(f"\n{'='*70}")
    print(f"🎯 Authenticity Score: {results['authenticity_score']}%")
    print(f"⚠️  Deepfake Probability: {results['deepfake_probability']}%")
    print(f"📈 Confidence Level: {results['confidence']}%")
    print(f"{'='*70}")
    
    # Final verdict
    print(f"\n{results['summary']['verdict']}")
    
    # Video info
    if 'video_info' in results:
        info = results['video_info']
        print(f"\n📹 Video Information:")
        print(f"   - Resolution: {info.get('resolution', 'N/A')}")
        print(f"   - Duration: {info.get('duration', 0):.2f} seconds")
        print(f"   - Frame Rate: {info.get('fps', 0):.2f} FPS")
        print(f"   - Total Frames: {info.get('total_frames', 0)}")
    
    # Blink rate
    if 'blink_rate_analysis' in results:
        blink = results['blink_rate_analysis']
        print(f"\n👁️  Blink Rate Analysis:")
        print(f"   - Rate: {blink['rate']:.1f} blinks/minute")
        print(f"   - Status: {blink['status']}")
        print(f"   - Suspicion Level: {blink['suspicion']}")
    
    # Key findings
    if results['summary']['key_findings']:
        print(f"\n🔍 Key Findings:")
        for finding in results['summary']['key_findings']:
            print(f"   {finding}")
    
    # Detailed analysis
    print(f"\n📊 Detailed Analysis:")
    analysis = results['detailed_analysis']
    
    categories = {
        'blink_detection': '👁️  Blink Detection',
        'face_tracking': '👤 Face Tracking',
        'optical_flow': '🌊 Optical Flow',
        'frequency_analysis': '📡 Frequency Analysis',
        'compression_artifacts': '🗜️  Compression Artifacts',
        'color_consistency': '🎨 Color Consistency',
        'noise_patterns': '📊 Noise Patterns',
        'edge_coherence': '✏️  Edge Coherence',
        'gan_fingerprints': '🤖 GAN Fingerprints'
    }
    
    for key, label in categories.items():
        if key in analysis:
            value = analysis[key]
            # Determine indicator
            if key in ['frequency_analysis', 'compression_artifacts', 'gan_fingerprints']:
                # For inverse metrics
                if value < 30:
                    indicator = '✅'
                elif value < 60:
                    indicator = '⚠️'
                else:
                    indicator = '🚨'
            else:
                # For normal metrics
                if value > 70:
                    indicator = '✅'
                elif value > 40:
                    indicator = '⚠️'
                else:
                    indicator = '🚨'
            
            print(f"   {indicator} {label}: {value:.1f}%")
    
    # Suspicious moments
    if results['summary']['suspicious_moments']:
        print(f"\n⏰ Suspicious Moments (Top {len(results['summary']['suspicious_moments'])} cases):")
        for i, moment in enumerate(results['summary']['suspicious_moments'], 1):
            print(f"   {i}. Time {moment['time']}: {moment['issue']}")
            print(f"      Severity: {moment['severity']}")
    
    # Technical details
    if results['summary']['technical_details']:
        print(f"\n🔧 Technical Details:")
        for detail in results['summary']['technical_details']:
            print(f"   • {detail}")
    
    # Recommendations
    if results['summary']['recommendations']:
        print(f"\n💡 Recommendations:")
        for rec in results['summary']['recommendations']:
            print(f"   {rec}")
    
    print("\n" + "="*70)


def main():
    """
    Main program
    """
    print("\n" + "="*70)
    print("🔍 ADVANCED DEEPFAKE DETECTION SYSTEM")
    print("   Professional Video Analysis v2.0")
    print("   No MediaPipe - 100% Deep Analysis")
    print("="*70 + "\n")
    
    print("🎯 Features:")
    print("   ✅ Eye Blink Detection")
    print("   ✅ Face Movement Tracking")
    print("   ✅ Optical Flow Analysis")
    print("   ✅ GAN Fingerprint Detection")
    print("   ✅ Frequency Analysis")
    print("   ✅ Compression Artifact Detection")
    print("   ✅ Noise Pattern Analysis")
    print("   ✅ Edge Coherence Check")
    print("   ✅ Color Consistency Analysis\n")
    
    video_path = input("📁 Enter video path (or drag and drop here): ").strip().strip('"').strip("'")
    
    if not video_path:
        print("❌ No video path provided!")
        return
    
    import os
    if not os.path.exists(video_path):
        print(f"❌ File not found: {video_path}")
        return
    
    # Check file size
    file_size = os.path.getsize(video_path) / (1024 * 1024)  # MB
    print(f"\n📦 File size: {file_size:.2f} MB")
    
    # Check file extension
    file_ext = os.path.splitext(video_path)[1].lower()
    supported_formats = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv', '.webm']
    
    if file_ext not in supported_formats:
        print(f"⚠️  Warning: Extension {file_ext} may not be fully supported")
        print(f"   Supported formats: {', '.join(supported_formats)}")
        choice = input("   Continue anyway? (y/n): ")
        if choice.lower() != 'y':
            return
    
    print("\n🚀 Starting analysis...")
    print("⏳ This may take a few minutes depending on video length...\n")
    
    # Start analysis
    detector = AdvancedDeepfakeDetector()
    
    try:
        results = detector.analyze_video(video_path)
        
        if 'error' in results:
            print(f"\n❌ Error: {results['error']}")
            if 'details' in results:
                print("\n🔍 Problem Details:")
                for detail in results['details']:
                    print(f"   {detail}")
                
                # Suggest solution
                print("\n💡 Suggested Solution:")
                print("   1. Use FFmpeg to convert the video:")
                print(f"      ffmpeg -i \"{video_path}\" -c:v libx264 -crf 23 -preset medium output.mp4")
                print("\n   2. Or use HandBrake (free software) to re-encode the video")
                print("   3. Make sure the video was fully downloaded and is not corrupted")
            return
        
        # Print report
        print_analysis_report(results)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"deepfake_analysis_{timestamp}.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"\n💾 Full report saved to: {output_file}")
        
        # Additional statistics
        print(f"\n📈 Analysis Statistics:")
        print(f"   - Total frames analyzed: {detector.frame_count}")
        print(f"   - Blinks detected: {detector.blink_counter}")
        print(f"   - Anomalies detected: {len(results.get('anomalies', []))}")
        
        print("\n" + "="*70)
        print("✅ ANALYSIS COMPLETED SUCCESSFULLY!")
        print("="*70 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error during analysis:")
        print(f"   {str(e)}")
        import traceback
        print("\n📋 Error details:")
        traceback.print_exc()
        
        print("\n💡 Suggestions:")
        print("   1. Make sure the video is not corrupted")
        print("   2. Try converting the video to standard MP4 format")
        print("   3. Ensure all required libraries are installed:")
        print("      pip install opencv-python numpy scipy scikit-learn")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Program stopped by user")
    except Exception as e:
        print(f"\n❌ Unexpected error: {str(e)}")