import tkinter as tk
from tkinter import ttk, messagebox
import random
import time
import pandas as pd
import os
import sys
from datetime import datetime
import statistics
import numpy as np

# Importaciones para el modelo de ML
import tensorflow as tf
from tensorflow.keras.models import load_model
import joblib
import json


class D2MLPredictor:
    """
    Clase para cargar y usar el modelo de red neuronal entrenado del Test D2.
    VERSIÓN ACTUALIZADA: Usa modelo v2 con 32 features
    """
    
    # ============================================================
    # CONFIGURACIÓN DE FEATURES (32 features - NUEVO MODELO)
    # ============================================================
    EXPECTED_FEATURES = [
        'age', 'TN', 'TA', 'O', 'C', 'TOT', 'CON', 'CP_percent',
        'total_time_seconds', 'mean_time_per_line', 'cv_time_percent',
        'processing_speed_cpm', 'efficiency_TA_per_min', 'FA', 'GQ',
        'fatigue_hits_percent', 'consistency_range',
        'block_1_hits', 'block_2_hits', 'block_3_hits', 'block_4_hits', 'block_5_hits',
        'omission_rate', 'commission_rate', 'accuracy_rate',
        'error_pattern_code', 'adjusted_score_by_age',
        'education_Primaria', 'education_Secundaria', 'education_Universitario',
        'hand_dominance_Derecha', 'hand_dominance_Izquierda'
    ]
    
    def __init__(self, model_path='d2_mlp_model_v2.keras', scaler_path='d2_scaler_v2.joblib'):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.model_info = {}
        self.profile_mapping = {
            0: 'Control_Sano',
            1: 'TDAH_Desatento',
            2: 'TDAH_Hiperactivo',
            3: 'TDAH_Combinado',
            4: 'Deterioro_Leve',
            5: 'Fatiga_Cronica',
            6: 'Alta_Funcion',
            7: 'Ansiedad'
        }
        
        # Descripciones clínicas detalladas para cada perfil
        self.clinical_descriptions = {
            'Control_Sano': {
                'nombre': 'Control Sano',
                'descripcion': 'Rendimiento atencional dentro de parámetros normales.',
                'caracteristicas': ['Alta precisión (CP > 90%)', 'Baja variabilidad temporal', 
                                  'Mínima fatiga', 'Equilibrio entre velocidad y precisión'],
                'recomendaciones': 'No se requieren intervenciones. Mantener hábitos saludables.',
                'severidad': 'Normal'
            },
            'TDAH_Desatento': {
                'nombre': 'TDAH Tipo Desatento',
                'descripcion': 'Patrón consistente con déficit de atención sin hiperactividad.',
                'caracteristicas': ['Alto índice de omisiones', 'Velocidad lenta y variable',
                                  'Alta fatiga', 'Baja consistencia entre líneas'],
                'recomendaciones': 'Evaluación neuropsicológica completa. Considerar estrategias de compensación atencional.',
                'severidad': 'Moderada-Alta'
            },
            'TDAH_Hiperactivo': {
                'nombre': 'TDAH Tipo Hiperactivo-Impulsivo',
                'descripcion': 'Patrón de impulsividad motora con velocidad excesiva.',
                'caracteristicas': ['Alto índice de comisiones', 'Velocidad rápida pero imprecisa',
                                  'Baja tasa de aciertos', 'Patrón errático'],
                'recomendaciones': 'Evaluación conductual y considerar intervención farmacológica si es severo.',
                'severidad': 'Moderada'
            },
            'TDAH_Combinado': {
                'nombre': 'TDAH Tipo Combinado',
                'descripcion': 'Patrón mixto con déficits atencionales e impulsividad.',
                'caracteristicas': ['Altas omisiones Y comisiones', 'Rendimiento muy inconsistente',
                                  'Fatiga severa', 'Peor desempeño en segunda mitad'],
                'recomendaciones': 'Evaluación multidisciplinaria urgente. Requiere tratamiento integral.',
                'severidad': 'Alta'
            },
            'Deterioro_Leve': {
                'nombre': 'Deterioro Cognitivo Leve',
                'descripcion': 'Patrón sugestivo de declive cognitivo, típico en adultos mayores.',
                'caracteristicas': ['Velocidad muy lenta', 'Alta variabilidad temporal',
                                  'Fatiga severa', 'Baja eficiencia general'],
                'recomendaciones': 'Evaluación geriátrica completa. Descartar demencia o condiciones neurológicas.',
                'severidad': 'Moderada-Alta'
            },
            'Fatiga_Cronica': {
                'nombre': 'Síndrome de Fatiga Crónica',
                'descripcion': 'Patrón extremo de decaimiento del rendimiento.',
                'caracteristicas': ['Fatiga extrema (> -40%)', 'Decaimiento progresivo marcado',
                                  'Velocidad lenta', 'Baja resistencia atencional'],
                'recomendaciones': 'Evaluación médica integral. Descartar condiciones médicas subyacentes.',
                'severidad': 'Alta'
            },
            'Alta_Funcion': {
                'nombre': 'Rendimiento Superior',
                'descripcion': 'Perfil de atleta cognitivo con rendimiento excepcional.',
                'caracteristicas': ['Precisión muy alta (> 95%)', 'Velocidad rápida y consistente',
                                  'Sin fatiga', 'Eficiencia máxima'],
                'recomendaciones': 'Mantener entrenamiento cognitivo. Excelente reserva cognitiva.',
                'severidad': 'Superior al promedio'
            },
            'Ansiedad': {
                'nombre': 'Trastorno de Ansiedad',
                'descripcion': 'Patrón de rendimiento afectado por estado de hipervigilancia.',
                'caracteristicas': ['Alta variabilidad temporal', 'Patrón inconsistente',
                                  'Velocidad variable', 'Errores por prisa excesiva'],
                'recomendaciones': 'Evaluación psicológica. Considerar técnicas de relajación y manejo del estrés.',
                'severidad': 'Moderada'
            }
        }
        
        # Cargar modelo y scaler si existen
        self.load_model(model_path, scaler_path)
    
    def load_model(self, model_path, scaler_path):
        """Carga el modelo entrenado y el scaler"""
        try:
            if os.path.exists(model_path):
                self.model = load_model(model_path)
                # Extraer información del modelo para verificación
                self.model_info['architecture'] = [layer.name for layer in self.model.layers]
                self.model_info['input_shape'] = self.model.input_shape
                self.model_info['output_shape'] = self.model.output_shape
                self.model_info['parameters'] = self.model.count_params()
                print(f"✅ Modelo cargado: {model_path}")
                print(f"   Arquitectura: {self.model_info['architecture']}")
                print(f"   Parámetros: {self.model_info['parameters']:,}")
                print(f"   Features esperadas: {self.model.input_shape[1]}")
            else:
                print(f"⚠️ Modelo no encontrado: {model_path}")
                self.model = None
                
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
                print(f"✅ Scaler cargado: {scaler_path}")
                print(f"   Features del scaler: {self.scaler.n_features_in_}")
                
                # Verificar que coincidan las dimensiones
                if self.model and self.scaler.n_features_in_ != self.model.input_shape[1]:
                    print(f"❌ ERROR: Scaler tiene {self.scaler.n_features_in_} features pero modelo espera {self.model.input_shape[1]}")
            else:
                print(f"⚠️ Scaler no encontrado: {scaler_path}")
                self.scaler = None
                
        except Exception as e:
            print(f"❌ Error cargando modelo: {e}")
            self.model = None
            self.scaler = None
    
    def prepare_features(self, test_data):
        """
        Prepara las features exactamente como las espera el modelo (32 features).
        """
        # Extraer datos del test
        age = int(test_data.get('age', 25))
        TN = test_data.get('TN', 0)
        TA = test_data.get('TA', 0)
        O = test_data.get('O', 0)
        C = test_data.get('C', 0)
        TOT = O + C
        CON = TA - TOT
        CP = (CON / TN * 100) if TN > 0 else 0
        
        total_time = test_data.get('total_time', 280)
        mean_time_per_line = total_time / 14
        cv_time = test_data.get('cv_time', 10)
        
        processing_speed = (47 * 14 / total_time) * 60 if total_time > 0 else 0
        efficiency = (TA / total_time) * 60 if total_time > 0 else 0
        
        FA = TA / total_time if total_time > 0 else 0
        GQ = (TA ** 2) / (TN * total_time) if TN > 0 and total_time > 0 else 0
        
        fatigue_hits = test_data.get('fatigue_hits', 0)
        consistency_range = test_data.get('consistency', 10)
        
        # Bloques
        block_hits = test_data.get('block_hits', [TA//5]*5)
        if len(block_hits) < 5:
            block_hits = [TA//5]*5
        
        omission_rate = (O / TN * 100) if TN > 0 else 0
        commission_rate = (C / TN * 100) if TN > 0 else 0
        accuracy_rate = (TA / TN * 100) if TN > 0 else 0
        
        # Determinar patrón de error
        if O > C * 2.5:
            error_pattern_code = 1
        elif C > O * 2.5:
            error_pattern_code = 2
        elif O > C:
            error_pattern_code = 3
        elif C > O:
            error_pattern_code = 4
        else:
            error_pattern_code = 5
        
        # Score ajustado por edad
        age_factor = 1.0
        if age < 18:
            age_factor = 0.92
        elif age > 60:
            age_factor = 0.85
        elif age > 45:
            age_factor = 0.95
        
        adjusted_score = CP * age_factor
        
        # One-hot encoding para educación y mano
        education = test_data.get('education', 'Universitario')
        hand = test_data.get('hand', 'Derecha')
        
        edu_primaria = 1 if education == 'Primaria' else 0
        edu_secundaria = 1 if education == 'Secundaria' else 0
        edu_universitario = 1 if education == 'Universitario' else 0
        
        hand_derecha = 1 if hand == 'Derecha' else 0
        hand_izquierda = 1 if hand == 'Izquierda' else 0
        
        # Crear diccionario con las 32 features en orden exacto
        features_dict = {
            'age': age,
            'TN': TN,
            'TA': TA,
            'O': O,
            'C': C,
            'TOT': TOT,
            'CON': CON,
            'CP_percent': CP,
            'total_time_seconds': total_time,
            'mean_time_per_line': mean_time_per_line,
            'cv_time_percent': cv_time,
            'processing_speed_cpm': processing_speed,
            'efficiency_TA_per_min': efficiency,
            'FA': FA,
            'GQ': GQ,
            'fatigue_hits_percent': fatigue_hits,
            'consistency_range': consistency_range,
            'block_1_hits': block_hits[0],
            'block_2_hits': block_hits[1],
            'block_3_hits': block_hits[2],
            'block_4_hits': block_hits[3],
            'block_5_hits': block_hits[4],
            'omission_rate': omission_rate,
            'commission_rate': commission_rate,
            'accuracy_rate': accuracy_rate,
            'error_pattern_code': error_pattern_code,
            'adjusted_score_by_age': adjusted_score,
            'education_Primaria': edu_primaria,
            'education_Secundaria': edu_secundaria,
            'education_Universitario': edu_universitario,
            'hand_dominance_Derecha': hand_derecha,
            'hand_dominance_Izquierda': hand_izquierda
        }
        
        # Crear DataFrame con el orden exacto de 32 features
        df = pd.DataFrame([features_dict])[self.EXPECTED_FEATURES]
        
        return df
    
    def predict(self, test_data):
        """
        Realiza predicción con el modelo de red neuronal.
        """
        if self.model is None:
            return {
                'error': 'Modelo no disponible',
                'prediction': 'No se pudo realizar',
                'confidence': 0,
                'model_used': False
            }
        
        # Preparar features (32 columnas)
        X = self.prepare_features(test_data)
        
        # Verificar dimensionalidad
        if X.shape[1] != 32:
            return {
                'error': f'Dimensionalidad incorrecta: se esperaban 32 features, se encontraron {X.shape[1]}',
                'model_used': False
            }
        
        # Escalar si hay scaler
        if self.scaler is not None:
            try:
                X_scaled = self.scaler.transform(X)
                scaling_applied = True
                print(f"✅ Scaling aplicado correctamente (32 features)")
            except Exception as e:
                print(f"⚠️ Error al escalar: {e}")
                X_scaled = X.values
                scaling_applied = False
        else:
            X_scaled = X.values
            scaling_applied = False
        
        # Predecir
        probabilities = self.model.predict(X_scaled, verbose=0)[0]
        predicted_class = np.argmax(probabilities)
        confidence = probabilities[predicted_class]
        
        profile_name = self.profile_mapping[predicted_class]
        clinical_info = self.clinical_descriptions[profile_name]
        
        # Preparar resultado completo
        result = {
            'predicted_profile': profile_name,
            'predicted_code': int(predicted_class),
            'confidence': float(confidence),
            'confidence_percent': f"{confidence*100:.1f}%",
            'all_probabilities': {
                self.profile_mapping[i]: float(prob) 
                for i, prob in enumerate(probabilities)
            },
            'clinical_info': clinical_info,
            'risk_level': 'Alto' if confidence > 0.8 else 'Moderado' if confidence > 0.6 else 'Bajo',
            'features_used': X.to_dict('records')[0],
            'model_used': True,
            'scaling_applied': scaling_applied,
            'raw_probabilities': probabilities.tolist(),
            'input_features_shape': X.shape,
            'scaled_features_sample': X_scaled[0][:5].tolist() if scaling_applied else []
        }
        
        return result
    
    def get_model_summary(self):
        """Retorna resumen del modelo para modo desarrollador"""
        if self.model is None:
            return "Modelo no cargado"
        
        summary = []
        summary.append("=" * 60)
        summary.append("RESUMEN DEL MODELO DE RED NEURONAL")
        summary.append("=" * 60)
        summary.append(f"Archivo: d2_mlp_model_v2.keras")
        summary.append(f"Total de parámetros: {self.model_info.get('parameters', 'N/A'):,}")
        summary.append(f"Forma de entrada: {self.model_info.get('input_shape', 'N/A')}")
        summary.append(f"Forma de salida: {self.model_info.get('output_shape', 'N/A')}")
        summary.append(f"\nFeatures esperadas por el scaler ({len(self.EXPECTED_FEATURES)}):")
        for i, feat in enumerate(self.EXPECTED_FEATURES, 1):
            summary.append(f"  {i:2d}. {feat}")
        
        summary.append("\nArquitectura de capas:")
        
        for i, layer in enumerate(self.model.layers):
            try:
                output_shape = layer.output.shape
            except:
                output_shape = "Desconocido"
            summary.append(f"  {i+1}. {layer.name}: {output_shape}")
        
        summary.append("\nPerfiles de salida:")
        for code, name in self.profile_mapping.items():
            summary.append(f"  {code}: {name}")
        
        return "\n".join(summary)


class TestD2App:
    def __init__(self, root):
        self.root = root
        self.root.title("Test D2 - Evaluación Psicológica con IA")
        self.root.geometry("1400x900")
        self.root.configure(bg="#1a1a2e")
        
        # Inicializar predictor de ML
        self.ml_predictor = D2MLPredictor()
        
        # Variable para almacenar predicción (inicializar vacía)
        self.ml_prediction = None
        
        # Directorio de resultados
        self.results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados_d2")
        os.makedirs(self.results_dir, exist_ok=True)
        
        self.colors = {
            'bg': "#1a1a2e", 'primary': "#16213e", 'secondary': "#0f3460",
            'accent': "#e94560", 'success': "#00d9ff", 'warning': "#f9a825",
            'text': "#eaeaea", 'selected': "#00d9ff",
            'wrong': "#e94560", 'info': "#3498db", 'dev': "#9b59b6"
        }
        
        self.total_lines = 14
        self.time_per_line = 20
        self.chars_per_line = 47
        
        self.show_main_menu()
    
    def show_main_menu(self):
        self.clear_window()
        
        main_frame = tk.Frame(self.root, bg=self.colors['bg'])
        main_frame.pack(expand=True, fill='both', padx=50, pady=50)
        
        tk.Label(main_frame, text="TEST D2 - EVALUACIÓN PSICOLÓGICA CON IA", 
                font=('Helvetica', 32, 'bold'),
                bg=self.colors['bg'], fg=self.colors['success']).pack(pady=20)
        
        # Indicador de estado del modelo
        model_status = "🟢 Modelo IA Activo" if self.ml_predictor.model else "🔴 Modelo IA No Disponible"
        tk.Label(main_frame, text=model_status, 
                font=('Helvetica', 12),
                bg=self.colors['bg'], 
                fg=self.colors['success'] if self.ml_predictor.model else self.colors['wrong']).pack()
        
        info = tk.Frame(main_frame, bg=self.colors['primary'], padx=30, pady=30)
        info.pack(pady=20, fill='x')
        
        instrucciones = """INSTRUCCIONES:
        
• Marca todas las 'd' con exactamente 2 rayas
• No recibirás pistas durante el test
• Trabaja lo más rápido y preciso posible
• 20 segundos por línea, 14 líneas en total
• Al finalizar, el sistema IA analizará tus resultados"""
        
        tk.Label(info, text=instrucciones, font=('Courier', 14),
                bg=self.colors['primary'], fg=self.colors['text'], justify='left').pack()
        
        btn_frame = tk.Frame(main_frame, bg=self.colors['bg'])
        btn_frame.pack(pady=40)
        
        tk.Button(btn_frame, text="🚀 INICIAR EVALUACIÓN", 
                 font=('Helvetica', 18, 'bold'),
                 bg=self.colors['success'], fg='black', padx=50, pady=25,
                 command=self.show_participant_form, cursor='hand2').pack(side='left', padx=10)
        
        tk.Button(btn_frame, text="📊 VER HISTORIAL", 
                 font=('Helvetica', 18, 'bold'),
                 bg=self.colors['secondary'], fg='white', padx=50, pady=25,
                 command=self.show_history, cursor='hand2').pack(side='left', padx=10)
        
        # NUEVO: Botón modo desarrollador
        tk.Button(btn_frame, text="🔧 MODO DESARROLLADOR", 
                 font=('Helvetica', 18, 'bold'),
                 bg=self.colors['dev'], fg='white', padx=50, pady=25,
                 command=self.show_developer_mode, cursor='hand2').pack(side='left', padx=10)
    
    def show_developer_mode(self):
        """Muestra información técnica del modelo como en Colab"""
        self.clear_window()
        
        # Frame principal con scrollbar
        main_canvas = tk.Canvas(self.root, bg=self.colors['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollable_frame = tk.Frame(main_canvas, bg=self.colors['bg'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )
        
        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=scrollbar.set)
        
        main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Frame de contenido
        frame = tk.Frame(scrollable_frame, bg=self.colors['bg'])
        frame.pack(expand=True, fill='both', padx=30, pady=30)
        
        tk.Label(frame, text="🔧 MODO DESARROLLADOR - INFORMACIÓN DEL MODELO", 
                font=('Helvetica', 24, 'bold'),
                bg=self.colors['bg'], fg=self.colors['dev']).pack(pady=10)
        
        # BOTÓN VOLVER ARRIBA (más visible)
        tk.Button(frame, text="⬅️ VOLVER AL MENÚ PRINCIPAL", 
                 font=('Helvetica', 16, 'bold'),
                 bg=self.colors['accent'], fg='white', padx=50, pady=20,
                 command=self.show_main_menu).pack(pady=20)
        
        # Crear notebook con pestañas
        notebook = ttk.Notebook(frame)
        notebook.pack(expand=True, fill='both', pady=20)
        
        # Pestaña 1: Resumen del Modelo
        tab1 = tk.Frame(notebook, bg=self.colors['primary'])
        notebook.add(tab1, text="Resumen del Modelo")
        
        text_widget = tk.Text(tab1, wrap=tk.WORD, font=('Courier', 10),
                             bg=self.colors['primary'], fg=self.colors['text'],
                             padx=20, pady=20)
        text_widget.pack(expand=True, fill='both')
        
        summary = self.ml_predictor.get_model_summary()
        text_widget.insert('1.0', summary)
        text_widget.config(state='disabled')
        
        # Pestaña 2: Arquitectura Visual
        tab2 = tk.Frame(notebook, bg=self.colors['primary'])
        notebook.add(tab2, text="Arquitectura de Red")
        
        if self.ml_predictor.model:
            # Crear visualización de la arquitectura
            arch_frame = tk.Frame(tab2, bg=self.colors['primary'])
            arch_frame.pack(expand=True, fill='both', padx=20, pady=20)
            
            tk.Label(arch_frame, text="ARQUITECTURA DE LA RED NEURONAL", 
                    font=('Helvetica', 16, 'bold'),
                    bg=self.colors['primary'], fg=self.colors['success']).pack(pady=10)
            
            # Mostrar capas como bloques visuales
            layer_frame = tk.Frame(arch_frame, bg=self.colors['primary'])
            layer_frame.pack(pady=20)
            
            layers_info = [
                ("Input Layer", "32 features", self.colors['info']),
                ("Dense Layer 1", "128 neuronas\n(ReLU)", self.colors['success']),
                ("Dense Layer 2", "64 neuronas\n(ReLU)", self.colors['success']),
                ("Output Layer", "8 clases\n(Softmax)", self.colors['accent'])
            ]
            
            for i, (name, details, color) in enumerate(layers_info):
                block = tk.Frame(layer_frame, bg=color, padx=20, pady=15, relief='raised', bd=2)
                block.pack(pady=5, fill='x')
                tk.Label(block, text=name, font=('Helvetica', 12, 'bold'),
                        bg=color, fg='white').pack()
                tk.Label(block, text=details, font=('Helvetica', 10),
                        bg=color, fg='white').pack()
                
                if i < len(layers_info) - 1:
                    tk.Label(layer_frame, text="↓", font=('Helvetica', 20),
                            bg=self.colors['primary'], fg=self.colors['text']).pack()
            
            # Información de parámetros
            params_text = f"""
Total de parámetros entrenables: {self.ml_predictor.model_info.get('parameters', 'N/A'):,}

Fórmula de cálculo:
- Capa 1: (32 inputs × 128) + 128 biases = 4,224
- Capa 2: (128 × 64) + 64 biases = 8,256  
- Output: (64 × 8) + 8 biases = 520
- Total: 13,000 parámetros
            """
            tk.Label(arch_frame, text=params_text, font=('Courier', 10),
                    bg=self.colors['primary'], fg=self.colors['text'],
                    justify='left').pack(pady=20)
        
        # Pestaña 3: Perfiles de Entrenamiento
        tab3 = tk.Frame(notebook, bg=self.colors['primary'])
        notebook.add(tab3, text="Perfiles de Entrenamiento")
        
        profiles_text = """
PERFILES CLÍNICOS USADOS PARA ENTRENAR EL MODELO:

0. Control_Sano          - Adulto sano sin patología
1. TDAH_Desatento        - TDAH tipo predominantemente desatento
2. TDAH_Hiperactivo      - TDAH tipo hiperactivo-impulsivo
3. TDAH_Combinado        - TDAH tipo combinado
4. Deterioro_Leve        - Deterioro cognitivo leve (adulto mayor)
5. Fatiga_Cronica        - Síndrome de fatiga crónica
6. Alta_Funcion          - Rendimiento superior (atleta cognitivo)
7. Ansiedad              - Trastorno de ansiedad generalizada

Cada perfil tiene características distintivas en:
• TA (Tasa de aciertos)
• O (Omisiones) 
• C (Comisiones)
• Patrones temporales
• Fatiga entre bloques
        """
        
        text_profiles = tk.Text(tab3, wrap=tk.WORD, font=('Courier', 11),
                               bg=self.colors['primary'], fg=self.colors['text'],
                               padx=20, pady=20)
        text_profiles.pack(expand=True, fill='both')
        text_profiles.insert('1.0', profiles_text)
        text_profiles.config(state='disabled')
        
        # Pestaña 4: Verificación de Funcionamiento
        tab4 = tk.Frame(notebook, bg=self.colors['primary'])
        notebook.add(tab4, text="Verificación")
        
        verify_frame = tk.Frame(tab4, bg=self.colors['primary'])
        verify_frame.pack(expand=True, fill='both', padx=20, pady=20)
        
        tk.Label(verify_frame, text="VERIFICACIÓN DEL SISTEMA", 
                font=('Helvetica', 16, 'bold'),
                bg=self.colors['primary'], fg=self.colors['success']).pack(pady=10)
        
        # Estado de componentes
        status_items = [
            ("Modelo Keras (.keras)", self.ml_predictor.model is not None),
            ("Scaler (.joblib)", self.ml_predictor.scaler is not None),
            ("TensorFlow", True),
            ("NumPy", True),
        ]
        
        for item, status in status_items:
            color = self.colors['success'] if status else self.colors['wrong']
            symbol = "✅" if status else "❌"
            tk.Label(verify_frame, text=f"{symbol} {item}", 
                    font=('Helvetica', 12),
                    bg=self.colors['primary'], fg=color).pack(anchor='w', pady=5)
        
        # Botón de prueba
        tk.Button(verify_frame, text="🧪 REALIZAR PREDICCIÓN DE PRUEBA", 
                 font=('Helvetica', 14, 'bold'),
                 bg=self.colors['success'], fg='black', padx=30, pady=15,
                 command=self.run_test_prediction).pack(pady=30)
        
        # BOTÓN VOLVER ABAJO TAMBIÉN (doble seguridad)
        tk.Button(frame, text="⬅️ VOLVER AL MENÚ PRINCIPAL", 
                 font=('Helvetica', 16, 'bold'),
                 bg=self.colors['accent'], fg='white', padx=50, pady=20,
                 command=self.show_main_menu).pack(pady=20)
        
        # Actualizar scrollregion
        scrollable_frame.update_idletasks()
        main_canvas.configure(scrollregion=main_canvas.bbox("all"))
    
    def run_test_prediction(self):
        """Ejecuta una predicción de prueba para verificar el sistema"""
        # Datos de prueba simulando un perfil de TDAH Desatento
        test_data = {
            'age': 28,
            'education': 'Universitario',
            'hand': 'Derecha',
            'TN': 120,
            'TA': 78,
            'O': 36,
            'C': 6,
            'total_time': 295,
            'cv_time': 18.5,
            'fatigue_hits': -22.5,
            'consistency': 15,
            'block_hits': [18, 16, 14, 12, 10]
        }
        
        result = self.ml_predictor.predict(test_data)
        
        # Mostrar resultado en ventana emergente
        if result.get('model_used'):
            msg = f"""
✅ PREDICCIÓN DE PRUEBA EXITOSA

Perfil detectado: {result['predicted_profile']}
Confianza: {result['confidence_percent']}
Scaling aplicado: {'Sí' if result['scaling_applied'] else 'No'}

Valores de entrada (primeros 5):
{list(result['features_used'].items())[:5]}

Valores escalados (muestra):
{result['scaled_features_sample']}

Probabilidades:
{chr(10).join([f"  {k}: {v*100:.1f}%" for k, v in sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]])}

✅ El modelo está funcionando correctamente
            """
            messagebox.showinfo("Verificación Exitosa", msg)
        else:
            messagebox.showerror("Error", "El modelo no pudo realizar la predicción")
    
    def show_participant_form(self):
        self.clear_window()
        
        # Canvas con scrollbar
        main_canvas = tk.Canvas(self.root, bg=self.colors['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollable_frame = tk.Frame(main_canvas, bg=self.colors['bg'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )
        
        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=scrollbar.set)
        
        main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        form_frame = tk.Frame(scrollable_frame, bg=self.colors['bg'], padx=100, pady=30)
        form_frame.pack(fill='both', expand=True)
        
        tk.Label(form_frame, text="DATOS DEL PARTICIPANTE", 
                font=('Helvetica', 28, 'bold'),
                bg=self.colors['bg'], fg=self.colors['success']).pack(pady=20)
        
        input_frame = tk.Frame(form_frame, bg=self.colors['primary'],
                              padx=50, pady=40, relief='raised', bd=3)
        input_frame.pack(pady=20, fill='x')
        
        # ID
        tk.Label(input_frame, text="ID del Participante:", 
                font=('Helvetica', 14, 'bold'),
                bg=self.colors['primary'], fg=self.colors['text']).pack(anchor='w', pady=(10,5))
        self.id_entry = tk.Entry(input_frame, font=('Helvetica', 14), 
                                bg=self.colors['secondary'],
                                fg='white', insertbackground='white')
        self.id_entry.pack(fill='x', pady=5, ipady=8)
        
        # Nombre
        tk.Label(input_frame, text="Nombre Completo:", 
                font=('Helvetica', 14, 'bold'),
                bg=self.colors['primary'], fg=self.colors['text']).pack(anchor='w', pady=(15,5))
        self.name_entry = tk.Entry(input_frame, font=('Helvetica', 14), 
                                  bg=self.colors['secondary'],
                                  fg='white', insertbackground='white')
        self.name_entry.pack(fill='x', pady=5, ipady=8)
        
        # Edad
        tk.Label(input_frame, text="Edad:", 
                font=('Helvetica', 14, 'bold'),
                bg=self.colors['primary'], fg=self.colors['text']).pack(anchor='w', pady=(15,5))
        self.age_entry = tk.Entry(input_frame, font=('Helvetica', 14), 
                                 bg=self.colors['secondary'],
                                 fg='white', insertbackground='white')
        self.age_entry.pack(fill='x', pady=5, ipady=8)
        
        # Género
        tk.Label(input_frame, text="Género:", 
                font=('Helvetica', 14, 'bold'),
                bg=self.colors['primary'], fg=self.colors['text']).pack(anchor='w', pady=(15,5))
        self.gender_var = tk.StringVar(value="Masculino")
        gender_frame = tk.Frame(input_frame, bg=self.colors['primary'])
        gender_frame.pack(fill='x', pady=5)
        
        for gender in ["Masculino", "Femenino", "Otro", "No especificado"]:
            tk.Radiobutton(gender_frame, text=gender, variable=self.gender_var,
                          value=gender, bg=self.colors['primary'],
                          fg=self.colors['text'], selectcolor=self.colors['accent'],
                          font=('Helvetica', 12)).pack(side='left', padx=15)
        
        # Educación
        tk.Label(input_frame, text="Nivel Educativo:", 
                font=('Helvetica', 14, 'bold'),
                bg=self.colors['primary'], fg=self.colors['text']).pack(anchor='w', pady=(20,5))
        self.edu_var = tk.StringVar(value="Universitario")
        edu_frame = tk.Frame(input_frame, bg=self.colors['primary'])
        edu_frame.pack(fill='x', pady=5)
        
        for edu in ["Primaria", "Secundaria", "Universitario", "Posgrado"]:
            tk.Radiobutton(edu_frame, text=edu, variable=self.edu_var,
                          value=edu, bg=self.colors['primary'],
                          fg=self.colors['text'], selectcolor=self.colors['accent'],
                          font=('Helvetica', 12)).pack(side='left', padx=15)
        
        # Mano dominante
        tk.Label(input_frame, text="Mano Dominante:", 
                font=('Helvetica', 14, 'bold'),
                bg=self.colors['primary'], fg=self.colors['text']).pack(anchor='w', pady=(20,5))
        self.hand_var = tk.StringVar(value="Derecha")
        hand_frame = tk.Frame(input_frame, bg=self.colors['primary'])
        hand_frame.pack(fill='x', pady=5)
        
        for hand in ["Derecha", "Izquierda", "Ambidiestro"]:
            tk.Radiobutton(hand_frame, text=hand, variable=self.hand_var,
                          value=hand, bg=self.colors['primary'],
                          fg=self.colors['text'], selectcolor=self.colors['accent'],
                          font=('Helvetica', 12)).pack(side='left', padx=15)
        
        # BOTONES
        btn_frame = tk.Frame(form_frame, bg=self.colors['bg'], pady=30)
        btn_frame.pack(fill='x', pady=30)
        
        tk.Button(btn_frame, text="⬅️ VOLVER AL MENÚ", 
                 font=('Helvetica', 14, 'bold'),
                 bg=self.colors['secondary'], fg='white', 
                 padx=30, pady=15,
                 command=self.show_main_menu, cursor='hand2').pack(side='left', padx=10)
        
        start_btn = tk.Button(btn_frame, text="✅ COMENZAR TEST", 
                             font=('Helvetica', 16, 'bold'),
                             bg=self.colors['success'], fg='black', 
                             padx=50, pady=20,
                             command=self.validate_and_start, cursor='hand2')
        start_btn.pack(side='right', padx=10)
        
        scrollable_frame.update_idletasks()
        main_canvas.configure(scrollregion=main_canvas.bbox("all"))
    
    def validate_and_start(self):
        self.participant_id = self.id_entry.get().strip()
        self.participant_name = self.name_entry.get().strip()
        
        if not self.participant_id or not self.participant_name:
            messagebox.showerror("Error", "Por favor completa ID y Nombre")
            return
        
        self.age = self.age_entry.get().strip() or "25"
        self.gender = self.gender_var.get()
        self.education = self.edu_var.get()
        self.hand = self.hand_var.get()
        
        self.start_test()
    
    def count_rays(self, top, bottom):
        count = 0
        if top:
            count += top.count('‖') * 2
            count += top.count('|')
        if bottom:
            count += bottom.count('‖') * 2
            count += bottom.count('|')
        return count
    
    def start_test(self):
        self.current_line = 0
        self.lines_data = []
        self.test_lines = []
        self.line_times = []
        
        for _ in range(self.total_lines):
            line = []
            for _ in range(self.chars_per_line):
                tipo = random.choices(
                    ['d2', 'd1', 'd0', 'p2', 'p1', 'p0'],
                    weights=[10, 5, 5, 5, 5, 5]
                )[0]
                
                if tipo == 'd2':
                    config = random.choice([
                        {'top': '‖', 'bottom': ''},
                        {'top': '', 'bottom': '‖'},
                        {'top': '|', 'bottom': '|'}
                    ])
                    char = {'letter': 'd', 'top': config['top'], 'bottom': config['bottom'], 'is_target': True}
                elif tipo == 'd1':
                    pos = random.choice(['top', 'bottom'])
                    char = {'letter': 'd', 'top': '|' if pos == 'top' else '', 'bottom': '|' if pos == 'bottom' else '', 'is_target': False}
                elif tipo == 'd0':
                    char = {'letter': 'd', 'top': '', 'bottom': '', 'is_target': False}
                elif tipo == 'p2':
                    config = random.choice([
                        {'top': '‖', 'bottom': ''},
                        {'top': '', 'bottom': '‖'},
                        {'top': '|', 'bottom': '|'}
                    ])
                    char = {'letter': 'p', 'top': config['top'], 'bottom': config['bottom'], 'is_target': False}
                elif tipo == 'p1':
                    pos = random.choice(['top', 'bottom'])
                    char = {'letter': 'p', 'top': '|' if pos == 'top' else '', 'bottom': '|' if pos == 'bottom' else '', 'is_target': False}
                else:
                    char = {'letter': 'p', 'top': '', 'bottom': '', 'is_target': False}
                
                total_rays = self.count_rays(char['top'], char['bottom'])
                char['is_target'] = (char['letter'] == 'd' and total_rays == 2)
                
                line.append(char)
            
            self.test_lines.append(line)
        
        self.show_line()
    
    def show_line(self):
        self.clear_window()
        
        if self.current_line >= self.total_lines:
            self.finish_test()
            return
        
        line_data = self.test_lines[self.current_line]
        
        header = tk.Frame(self.root, bg=self.colors['primary'], height=80)
        header.pack(fill='x', padx=5, pady=5)
        header.pack_propagate(False)
        
        tk.Label(header, text=f"LÍNEA {self.current_line + 1}/{self.total_lines}",
                font=('Helvetica', 20, 'bold'), bg=self.colors['primary'],
                fg=self.colors['success']).pack(side='left', padx=20, pady=20)
        
        self.status_label = tk.Label(header, text="Marcados: 0",
                                    font=('Helvetica', 18, 'bold'),
                                    bg=self.colors['primary'], fg=self.colors['warning'])
        self.status_label.pack(side='left', padx=30, pady=20)
        
        self.timer_label = tk.Label(header, text="20.0s", font=('Helvetica', 22, 'bold'),
                                   bg=self.colors['primary'], fg=self.colors['warning'])
        self.timer_label.pack(side='right', padx=20, pady=20)
        
        tk.Label(self.root, text="MARCA: d con 2 RAYAS",
                font=('Helvetica', 14, 'bold'), bg=self.colors['accent'], 
                fg='white').pack(fill='x', padx=5, pady=2)
        
        chars_frame = tk.Frame(self.root, bg=self.colors['bg'])
        chars_frame.pack(expand=True, fill='both', padx=10, pady=5)
        
        self.char_buttons = []
        self.current_selections = set()
        
        chars = self.test_lines[self.current_line]
        
        rows_config = [(0, 10), (10, 20), (20, 30), (30, 40), (40, 47)]
        
        for start, end in rows_config:
            row_frame = tk.Frame(chars_frame, bg=self.colors['bg'])
            row_frame.pack(pady=2, expand=True)
            
            for idx in range(start, min(end, len(chars))):
                char_info = chars[idx]
                self.create_compact_char(row_frame, idx, char_info)
        
        btn_frame = tk.Frame(self.root, bg=self.colors['bg'])
        btn_frame.pack(pady=5)
        
        tk.Button(btn_frame, text="✓ SIGUIENTE", font=('Helvetica', 14, 'bold'),
                 bg=self.colors['success'], fg='black', padx=30, pady=10,
                 command=self.next_line).pack(side='left', padx=10)
        
        self.progress_var = tk.DoubleVar(value=100)
        ttk.Progressbar(self.root, variable=self.progress_var, maximum=100,
                       length=400).pack(pady=5)
        
        self.line_start_time = time.time()
        self.update_timer()
    
    def create_compact_char(self, parent, idx, char_info):
        container = tk.Frame(parent, bg='white', padx=1, pady=1)
        container.pack(side='left', padx=2, expand=True)
        
        c = tk.Canvas(container, width=48, height=72, bg=self.colors['primary'],
                     highlightthickness=1, highlightbackground='gray')
        c.pack()
        
        top_text = char_info['top'] if char_info['top'] else ""
        c.create_text(24, 11, text=top_text, font=('Courier', 11, 'bold'),
                     fill=self.colors['text'], tags="top")
        
        c.create_text(24, 36, text=char_info['letter'], font=('Courier', 20, 'bold'),
                     fill=self.colors['text'], tags="letter")
        
        bottom_text = char_info['bottom'] if char_info['bottom'] else ""
        c.create_text(24, 61, text=bottom_text, font=('Courier', 11, 'bold'),
                     fill=self.colors['text'], tags="bottom")
        
        c.create_text(24, 70, text=str(idx), font=('Courier', 5), fill='gray')
        
        c.bind("<Button-1>", lambda e, i=idx, canvas=c: self.toggle(i, canvas))
        
        self.char_buttons.append({'canvas': c, 'info': char_info, 'selected': False})
    
    def toggle(self, idx, canvas):
        char_data = self.char_buttons[idx]
        
        if char_data['selected']:
            char_data['selected'] = False
            self.current_selections.discard(idx)
            canvas.config(bg=self.colors['primary'])
            canvas.itemconfig("letter", fill=self.colors['text'])
            canvas.config(highlightbackground='gray')
        else:
            char_data['selected'] = True
            self.current_selections.add(idx)
            canvas.config(bg=self.colors['selected'])
            canvas.itemconfig("letter", fill="black")
            canvas.config(highlightbackground=self.colors['selected'])
        
        self.status_label.config(text=f"Marcados: {len(self.current_selections)}")
    
    def update_timer(self):
        if self.current_line >= self.total_lines:
            return
        
        elapsed = time.time() - self.line_start_time
        remaining = max(0, self.time_per_line - elapsed)
        
        self.timer_label.config(text=f"{remaining:.1f}s")
        self.progress_var.set((remaining / self.time_per_line) * 100)
        
        if remaining <= 5:
            self.timer_label.config(fg=self.colors['accent'])
        
        if remaining > 0:
            self.root.after(100, self.update_timer)
        else:
            self.next_line()
    
    def next_line(self):
        line_time = time.time() - self.line_start_time
        self.line_times.append(line_time)
        
        targets = 0
        hits = 0
        omissions = 0
        commissions = 0
        
        for char in self.char_buttons:
            is_target = char['info']['is_target']
            is_selected = char['selected']
            
            if is_target:
                targets += 1
                if is_selected:
                    hits += 1
                else:
                    omissions += 1
            elif is_selected:
                commissions += 1
        
        self.lines_data.append({
            'line_number': self.current_line + 1,
            'targets_total': targets,
            'hits': hits,
            'omissions': omissions,
            'commissions': commissions,
            'time_seconds': round(line_time, 2),
            'time_used_percent': round((line_time / self.time_per_line) * 100, 1)
        })
        
        self.current_line += 1
        
        if self.current_line < self.total_lines:
            self.show_line()
        else:
            self.finish_test()
    
    def finish_test(self):
        # REINICiar predicción antes de calcular
        self.ml_prediction = None
        
        self.calculate_all_metrics()
        self.run_ml_prediction()  # Ejecutar predicción con IA
        self.save_complete_excel()
        self.show_complete_results()
    
    def calculate_all_metrics(self):
        self.TN = sum(l['targets_total'] for l in self.lines_data)
        self.TA = sum(l['hits'] for l in self.lines_data)
        self.O = sum(l['omissions'] for l in self.lines_data)
        self.C = sum(l['commissions'] for l in self.lines_data)
        self.TOT = self.O + self.C
        self.CON = self.TA - self.TOT
        self.CP = (self.CON / self.TN * 100) if self.TN > 0 else 0
        
        self.total_time = sum(l['time_seconds'] for l in self.lines_data)
        self.mean_time_per_line = statistics.mean([l['time_seconds'] for l in self.lines_data])
        self.time_variance = statistics.variance([l['time_seconds'] for l in self.lines_data]) if len(self.lines_data) > 1 else 0
        self.time_std = statistics.stdev([l['time_seconds'] for l in self.lines_data]) if len(self.lines_data) > 1 else 0
        
        total_chars = self.chars_per_line * self.total_lines
        self.processing_speed = (total_chars / self.total_time) * 60 if self.total_time > 0 else 0
        self.efficiency = (self.TA / self.total_time) * 60 if self.total_time > 0 else 0
        self.cv_time = (self.time_std / self.mean_time_per_line * 100) if self.mean_time_per_line > 0 else 0
        
        mid = len(self.lines_data) // 2
        first_half_hits = sum(l['hits'] for l in self.lines_data[:mid])
        second_half_hits = sum(l['hits'] for l in self.lines_data[mid:])
        first_half_time = sum(l['time_seconds'] for l in self.lines_data[:mid])
        second_half_time = sum(l['time_seconds'] for l in self.lines_data[mid:])
        
        self.fatigue_hits = ((second_half_hits - first_half_hits) / first_half_hits * 100) if first_half_hits > 0 else 0
        self.fatigue_time = ((second_half_time - first_half_time) / first_half_time * 100) if first_half_time > 0 else 0
        
        self.FA = self.TA / self.total_time if self.total_time > 0 else 0
        self.GQ = (self.TA / self.TN) * (self.TN / self.total_time) if self.TN > 0 and self.total_time > 0 else 0
        
        # Análisis por bloques para el modelo
        self.block_hits = []
        for i in range(0, 14, 3):
            block_lines = self.lines_data[i:i+3]
            if block_lines:
                block_hits = sum(l['hits'] for l in block_lines)
                self.block_hits.append(block_hits)
        
        # Asegurar 5 bloques
        while len(self.block_hits) < 5:
            self.block_hits.append(self.TA // 5)
        
        self.error_pattern = "Mixto"
        if self.O > self.C * 3:
            self.error_pattern = "Predominio Omisiones"
        elif self.C > self.O * 3:
            self.error_pattern = "Predominio Comisiones"
        elif self.O > self.C:
            self.error_pattern = "Mayor Omisiones"
        elif self.C > self.O:
            self.error_pattern = "Mayor Comisiones"
        
        hits_per_line = [l['hits'] for l in self.lines_data]
        self.consistency = max(hits_per_line) - min(hits_per_line) if hits_per_line else 0
        
        age = int(self.age) if self.age.isdigit() else 25
        age_factor = 1.0
        if age < 18:
            age_factor = 0.9
        elif age > 60:
            age_factor = 0.85
        elif age > 40:
            age_factor = 0.95
        
        self.adjusted_score = self.CP * age_factor
    
    def run_ml_prediction(self):
        """Ejecuta la predicción con el modelo de red neuronal"""
        if self.ml_predictor.model is None:
            self.ml_prediction = {
                'error': 'Modelo no disponible',
                'model_used': False
            }
            return
        
        # Preparar datos para el modelo
        test_data = {
            'age': int(self.age) if self.age.isdigit() else 25,
            'education': self.education,
            'hand': self.hand,
            'TN': self.TN,
            'TA': self.TA,
            'O': self.O,
            'C': self.C,
            'total_time': self.total_time,
            'cv_time': self.cv_time,
            'fatigue_hits': self.fatigue_hits,
            'consistency': self.consistency,
            'block_hits': self.block_hits
        }
        
        # Realizar predicción
        self.ml_prediction = self.ml_predictor.predict(test_data)
        print(f"✅ Predicción realizada: {self.ml_prediction['predicted_profile']}")
    
    def save_complete_excel(self):
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"D2_{self.participant_id}_{timestamp}.xlsx"
            filepath = os.path.join(self.results_dir, filename)
            
            with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
                # Hoja 1: Info del participante
                pd.DataFrame({
                    'Campo': ['ID', 'Nombre', 'Edad', 'Género', 'Educación', 'Mano', 'Fecha'],
                    'Valor': [self.participant_id, self.participant_name, self.age,
                             self.gender, self.education, self.hand,
                             datetime.now().strftime("%Y-%m-%d %H:%M")]
                }).to_excel(writer, sheet_name='Info', index=False)
                
                # Hoja 2: Métricas principales
                pd.DataFrame({
                    'Métrica': ['TN', 'TA', 'O', 'C', 'TOT', 'CON', 'CP%', 'FA', 'GQ'],
                    'Valor': [self.TN, self.TA, self.O, self.C, self.TOT, self.CON,
                             round(self.CP, 2), round(self.FA, 2), round(self.GQ, 2)]
                }).to_excel(writer, sheet_name='Metricas', index=False)
                
                # Hoja 3: Datos por línea
                pd.DataFrame(self.lines_data).to_excel(writer, sheet_name='Lineas', index=False)
                
                # Hoja 4: Predicción del modelo (solo si existe)
                if self.ml_prediction and self.ml_prediction.get('model_used'):
                    pred_data = {
                        'Perfil Predicho': [self.ml_prediction['predicted_profile']],
                        'Confianza': [self.ml_prediction['confidence_percent']],
                        'Nivel de Riesgo': [self.ml_prediction['risk_level']],
                        'Severidad': [self.ml_prediction['clinical_info']['severidad']],
                        'Descripción': [self.ml_prediction['clinical_info']['descripcion']],
                        'Recomendaciones': [self.ml_prediction['clinical_info']['recomendaciones']],
                        'Modelo Usado': ['Sí'],
                        'Scaling Aplicado': ['Sí' if self.ml_prediction.get('scaling_applied') else 'No']
                    }
                    
                    # Añadir probabilidades de todos los perfiles
                    for profile, prob in self.ml_prediction['all_probabilities'].items():
                        pred_data[f'Prob_{profile}'] = [f"{prob*100:.1f}%"]
                    
                    pd.DataFrame(pred_data).to_excel(writer, sheet_name='Diagnostico_IA', index=False)
                else:
                    # Si no hay predicción, crear hoja con error
                    pd.DataFrame({
                        'Estado': ['Error o modelo no disponible'],
                        'Mensaje': [self.ml_prediction.get('error', 'Desconocido') if self.ml_prediction else 'No se ejecutó predicción']
                    }).to_excel(writer, sheet_name='Diagnostico_IA', index=False)
                
                # Hoja 5: Datos para ML (features usadas)
                ml_data = {
                    'participant_id': [self.participant_id],
                    'age': [int(self.age) if self.age.isdigit() else 25],
                    'education': [self.education],
                    'hand': [self.hand],
                    'TN': [self.TN], 'TA': [self.TA], 'O': [self.O], 'C': [self.C],
                    'TOT': [self.TOT], 'CON': [self.CON], 'CP': [round(self.CP, 2)],
                    'total_time': [round(self.total_time, 2)],
                    'fatigue_hits': [round(self.fatigue_hits, 2)],
                    'error_pattern': [self.error_pattern]
                }
                pd.DataFrame(ml_data).to_excel(writer, sheet_name='ML_Features', index=False)
            
            self.excel_file = filepath
            print(f"✅ Excel guardado en: {filepath}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Error guardando Excel: {str(e)}")
            print(f"❌ Error al guardar: {e}")
            import traceback
            traceback.print_exc()
    
    def show_complete_results(self):
        self.clear_window()
        
        # Canvas con scrollbar para resultados extensos
        main_canvas = tk.Canvas(self.root, bg=self.colors['bg'], highlightthickness=0)
        scrollbar = ttk.Scrollbar(self.root, orient="vertical", command=main_canvas.yview)
        scrollable_frame = tk.Frame(main_canvas, bg=self.colors['bg'])
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: main_canvas.configure(scrollregion=main_canvas.bbox("all"))
        )
        
        main_canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        main_canvas.configure(yscrollcommand=scrollbar.set)
        
        main_canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        frame = tk.Frame(scrollable_frame, bg=self.colors['bg'])
        frame.pack(expand=True, fill='both', padx=30, pady=30)
        
        # Título
        tk.Label(frame, text="RESULTADOS FINALES - ANÁLISIS COMPLETO", 
                font=('Helvetica', 24, 'bold'), bg=self.colors['bg'], 
                fg=self.colors['success']).pack(pady=10)
        
        tk.Label(frame, text=f"{self.participant_name} | ID: {self.participant_id}",
                font=('Helvetica', 14), bg=self.colors['bg'], 
                fg=self.colors['text']).pack()
        
        # Verificación visual de que se usó el modelo
        if self.ml_prediction and self.ml_prediction.get('model_used'):
            model_verification = tk.Label(frame, 
                text=f"✅ Análisis realizado con modelo de Red Neuronal (Confianza: {self.ml_prediction['confidence_percent']})", 
                font=('Helvetica', 12, 'bold'),
                bg=self.colors['bg'], fg=self.colors['success'])
            model_verification.pack(pady=5)
        else:
            model_warning = tk.Label(frame, 
                text="⚠️ Modelo no disponible - Mostrando solo métricas tradicionales", 
                font=('Helvetica', 12, 'bold'),
                bg=self.colors['bg'], fg=self.colors['wrong'])
            model_warning.pack(pady=5)
        
        # SECCIÓN 1: MÉTRICAS TRADICIONALES
        metrics_frame = tk.LabelFrame(frame, text="MÉTRICAS DEL TEST D2", 
                                     font=('Helvetica', 14, 'bold'),
                                     bg=self.colors['primary'], fg=self.colors['success'],
                                     padx=20, pady=15)
        metrics_frame.pack(pady=15, fill='x')
        
        metrics_grid = tk.Frame(metrics_frame, bg=self.colors['primary'])
        metrics_grid.pack()
        
        metrics = [
            ("TA (Aciertos)", self.TA, self.colors['success']),
            ("O (Omisiones)", self.O, self.colors['wrong'] if self.O > 20 else self.colors['warning']),
            ("C (Comisiones)", self.C, self.colors['wrong'] if self.C > 5 else self.colors['success']),
            ("CP% (Precisión)", f"{self.CP:.1f}%", self.colors['success'] if self.CP > 80 else self.colors['warning'])
        ]
        
        for i, (label, value, color) in enumerate(metrics):
            cell = tk.Frame(metrics_grid, bg=self.colors['secondary'], padx=15, pady=10)
            cell.grid(row=0, column=i, padx=10, pady=5)
            tk.Label(cell, text=label, font=('Helvetica', 10), 
                    bg=self.colors['secondary'], fg='gray').pack()
            tk.Label(cell, text=str(value), font=('Helvetica', 20, 'bold'),
                    bg=self.colors['secondary'], fg=color).pack()
        
        # SECCIÓN 2: DIAGNÓSTICO CON IA
        if self.ml_prediction and self.ml_prediction.get('model_used'):
            diag_frame = tk.LabelFrame(frame, text="🧠 DIAGNÓSTICO ASISTIDO POR IA", 
                                      font=('Helvetica', 16, 'bold'),
                                      bg=self.colors['primary'], fg=self.colors['info'],
                                      padx=20, pady=15)
            diag_frame.pack(pady=15, fill='x')
            
            info = self.ml_prediction['clinical_info']
            
            # Perfil principal
            profile_header = tk.Frame(diag_frame, bg=self.colors['primary'])
            profile_header.pack(fill='x', pady=10)
            
            tk.Label(profile_header, text=f"Perfil Detectado: {info['nombre']}", 
                    font=('Helvetica', 20, 'bold'),
                    bg=self.colors['primary'], fg=self.colors['success']).pack(side='left')
            
            confidence_color = self.colors['success'] if self.ml_prediction['confidence'] > 0.8 else \
                             self.colors['warning'] if self.ml_prediction['confidence'] > 0.6 else self.colors['wrong']
            
            tk.Label(profile_header, 
                    text=f"Confianza: {self.ml_prediction['confidence_percent']}", 
                    font=('Helvetica', 14, 'bold'),
                    bg=self.colors['primary'], fg=confidence_color).pack(side='right')
            
            # Severidad
            severity_colors = {
                'Normal': self.colors['success'],
                'Superior al promedio': self.colors['success'],
                'Moderada': self.colors['warning'],
                'Moderada-Alta': self.colors['warning'],
                'Alta': self.colors['wrong']
            }
            sev_color = severity_colors.get(info['severidad'], self.colors['text'])
            
            tk.Label(diag_frame, text=f"Severidad: {info['severidad']}", 
                    font=('Helvetica', 14, 'bold'),
                    bg=self.colors['primary'], fg=sev_color).pack(anchor='w', pady=5)
            
            # Descripción
            desc_frame = tk.Frame(diag_frame, bg=self.colors['secondary'], padx=15, pady=10)
            desc_frame.pack(fill='x', pady=10)
            
            tk.Label(desc_frame, text="Descripción Clínica:", 
                    font=('Helvetica', 12, 'bold'),
                    bg=self.colors['secondary'], fg=self.colors['warning']).pack(anchor='w')
            tk.Label(desc_frame, text=info['descripcion'], 
                    font=('Helvetica', 11),
                    bg=self.colors['secondary'], fg=self.colors['text'],
                    wraplength=800, justify='left').pack(anchor='w', pady=5)
            
            # Características
            tk.Label(desc_frame, text="Características del Perfil:", 
                    font=('Helvetica', 12, 'bold'),
                    bg=self.colors['secondary'], fg=self.colors['warning']).pack(anchor='w', pady=(10,0))
            
            for char in info['caracteristicas']:
                tk.Label(desc_frame, text=f"• {char}", 
                        font=('Helvetica', 11),
                        bg=self.colors['secondary'], fg=self.colors['text']).pack(anchor='w', padx=20)
            
            # Recomendaciones
            rec_frame = tk.Frame(diag_frame, bg=self.colors['accent'], padx=15, pady=10)
            rec_frame.pack(fill='x', pady=10)
            
            tk.Label(rec_frame, text="📋 RECOMENDACIONES CLÍNICAS:", 
                    font=('Helvetica', 12, 'bold'),
                    bg=self.colors['accent'], fg='white').pack(anchor='w')
            tk.Label(rec_frame, text=info['recomendaciones'], 
                    font=('Helvetica', 11),
                    bg=self.colors['accent'], fg='white',
                    wraplength=800, justify='left').pack(anchor='w', pady=5)
            
            # Probabilidades de todos los perfiles
            prob_frame = tk.LabelFrame(diag_frame, text="Probabilidades por Perfil", 
                                      font=('Helvetica', 12, 'bold'),
                                      bg=self.colors['secondary'], fg=self.colors['text'])
            prob_frame.pack(fill='x', pady=10)
            
            probs = self.ml_prediction['all_probabilities']
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
            
            prob_grid = tk.Frame(prob_frame, bg=self.colors['secondary'])
            prob_grid.pack(pady=5)
            
            for i, (profile, prob) in enumerate(sorted_probs[:4]):  # Top 4
                is_predicted = profile == self.ml_prediction['predicted_profile']
                bg_color = self.colors['success'] if is_predicted else self.colors['secondary']
                fg_color = 'black' if is_predicted else self.colors['text']
                
                prob_cell = tk.Frame(prob_grid, bg=bg_color, padx=10, pady=5)
                prob_cell.grid(row=0, column=i, padx=5)
                
                tk.Label(prob_cell, text=profile.replace('_', ' '), 
                        font=('Helvetica', 10, 'bold' if is_predicted else 'normal'),
                        bg=bg_color, fg=fg_color).pack()
                tk.Label(prob_cell, text=f"{prob*100:.1f}%", 
                        font=('Helvetica', 12, 'bold'),
                        bg=bg_color, fg=fg_color).pack()
        
        else:
            # Mensaje si no hay modelo
            no_model_frame = tk.Frame(frame, bg=self.colors['wrong'], padx=20, pady=15)
            no_model_frame.pack(pady=15, fill='x')
            tk.Label(no_model_frame, 
                    text="⚠️ Modelo de IA no disponible. Mostrando solo métricas tradicionales.", 
                    font=('Helvetica', 12),
                    bg=self.colors['wrong'], fg='white').pack()
        
        # SECCIÓN 3: Interpretación tradicional
        interp_frame = tk.LabelFrame(frame, text="INTERPRETACIÓN ADICIONAL", 
                                    font=('Helvetica', 12, 'bold'),
                                    bg=self.colors['secondary'], fg=self.colors['text'],
                                    padx=15, pady=10)
        interp_frame.pack(fill='x', pady=10)
        
        interp_text = self.generate_interpretation()
        tk.Label(interp_frame, text=interp_text, font=('Helvetica', 11),
                bg=self.colors['secondary'], fg=self.colors['text'],
                wraplength=900).pack(pady=5)
        
        # Botones
        btn_frame = tk.Frame(frame, bg=self.colors['bg'])
        btn_frame.pack(pady=20)
        
        tk.Button(btn_frame, text="🏠 MENÚ", font=('Helvetica', 14, 'bold'),
                 bg=self.colors['secondary'], fg='white', padx=30, pady=10,
                 command=self.show_main_menu).pack(side='left', padx=5)
        
        tk.Button(btn_frame, text="💾 ABRIR EXCEL", font=('Helvetica', 14, 'bold'),
                 bg=self.colors['success'], fg='black', padx=30, pady=10,
                 command=self.open_excel).pack(side='left', padx=5)
        
        tk.Button(btn_frame, text="🔄 NUEVO", font=('Helvetica', 14, 'bold'),
                 bg=self.colors['accent'], fg='white', padx=30, pady=10,
                 command=self.show_participant_form).pack(side='left', padx=5)
        
        # Actualizar scrollregion
        scrollable_frame.update_idletasks()
        main_canvas.configure(scrollregion=main_canvas.bbox("all"))
    
    def generate_interpretation(self):
        parts = []
        if self.CP >= 95:
            parts.append("🟢 Excelente atención")
        elif self.CP >= 80:
            parts.append("🟡 Buena atención")
        elif self.CP >= 60:
            parts.append("🟠 Atención media")
        else:
            parts.append("🔴 Atención baja")
        
        if self.O > self.C * 2:
            parts.append(f"Predominio omisiones ({self.O} vs {self.C})")
        elif self.C > self.O * 2:
            parts.append(f"Predominio comisiones ({self.C} vs {self.O})")
        
        if self.fatigue_hits < -25:
            parts.append(f"Alta fatiga ({self.fatigue_hits:.0f}%)")
        
        return " | ".join(parts) if parts else "Normal"
    
    def open_excel(self):
        try:
            if hasattr(self, 'excel_file') and os.path.exists(self.excel_file):
                import subprocess
                subprocess.Popen(f'explorer "{self.excel_file}"', shell=True)
            else:
                messagebox.showerror("Error", f"Archivo no encontrado")
        except Exception as e:
            messagebox.showerror("Error", f"No se pudo abrir el archivo:\n{str(e)}")
    
    def show_history(self):
        self.clear_window()
        
        frame = tk.Frame(self.root, bg=self.colors['bg'])
        frame.pack(expand=True, fill='both', padx=50, pady=50)
        
        tk.Label(frame, text="HISTORIAL DE EVALUACIONES", 
                font=('Helvetica', 28, 'bold'),
                bg=self.colors['bg'], fg=self.colors['success']).pack(pady=20)
        
        try:
            files = [f for f in os.listdir(self.results_dir) if f.endswith('.xlsx')]
            
            if files:
                list_frame = tk.Frame(frame, bg=self.colors['bg'])
                list_frame.pack(fill='both', expand=True, padx=20, pady=20)
                
                scrollbar = ttk.Scrollbar(list_frame)
                scrollbar.pack(side='right', fill='y')
                
                listbox = tk.Listbox(list_frame, font=('Courier', 12), 
                                   bg=self.colors['primary'],
                                   fg=self.colors['text'], height=15, yscrollcommand=scrollbar.set)
                listbox.pack(fill='both', expand=True)
                scrollbar.config(command=listbox.yview)
                
                for f in sorted(files, reverse=True):
                    listbox.insert('end', f)
                
                def open_selected():
                    sel = listbox.curselection()
                    if sel:
                        filename = listbox.get(sel[0])
                        filepath = os.path.join(self.results_dir, filename)
                        if os.path.exists(filepath):
                            try:
                                import subprocess
                                subprocess.Popen(f'explorer "{filepath}"', shell=True)
                            except Exception as e:
                                messagebox.showerror("Error", f"No se pudo abrir:\n{str(e)}")
                        else:
                            messagebox.showerror("Error", f"Archivo no existe:\n{filepath}")
                
                btn_frame = tk.Frame(frame, bg=self.colors['bg'])
                btn_frame.pack(pady=10)
                
                tk.Button(btn_frame, text="📂 ABRIR SELECCIONADO", 
                         font=('Helvetica', 14, 'bold'),
                         bg=self.colors['success'], fg='black', padx=30, pady=10,
                         command=open_selected).pack(side='left', padx=5)
                
                tk.Button(btn_frame, text="🗑️ ELIMINAR", 
                         font=('Helvetica', 14, 'bold'),
                         bg=self.colors['wrong'], fg='white', padx=30, pady=10,
                         command=lambda: self.delete_file(listbox)).pack(side='left', padx=5)
            else:
                tk.Label(frame, text="No hay evaluaciones guardadas", 
                        font=('Helvetica', 16),
                        bg=self.colors['bg'], fg='gray').pack(pady=50)
                
        except Exception as e:
            tk.Label(frame, text=f"Error al cargar historial:\n{str(e)}", 
                    font=('Helvetica', 12),
                    bg=self.colors['bg'], fg=self.colors['wrong']).pack(pady=50)
        
        tk.Button(frame, text="⬅️ VOLVER AL MENÚ", 
                 font=('Helvetica', 14, 'bold'),
                 bg=self.colors['secondary'], fg='white', padx=40, pady=15,
                 command=self.show_main_menu).pack(pady=20)
    
    def delete_file(self, listbox):
        sel = listbox.curselection()
        if sel:
            filename = listbox.get(sel[0])
            filepath = os.path.join(self.results_dir, filename)
            
            if messagebox.askyesno("Confirmar", f"¿Eliminar {filename}?"):
                try:
                    os.remove(filepath)
                    listbox.delete(sel[0])
                    messagebox.showinfo("Éxito", "Archivo eliminado")
                except Exception as e:
                    messagebox.showerror("Error", f"No se pudo eliminar:\n{str(e)}")
    
    def clear_window(self):
        for widget in self.root.winfo_children():
            widget.destroy()


def main():
    root = tk.Tk()
    app = TestD2App(root)
    root.mainloop()


if __name__ == "__main__":
    main()