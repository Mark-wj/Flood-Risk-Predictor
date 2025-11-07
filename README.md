# 🌊 Flood Risk Prediction System

> Real-time Machine Learning Dashboard for Climate Action (SDG 13)
An AI-powered web application that predicts flood risk levels using 6 environmental factors and provides actionable recommendations for disaster preparedness.
![Project Screenshot](./images/Dash1.png)
![Project Screenshot](./images/Dash2.png)
![Project Screenshot](./images/Dash3.png)
![Project Screenshot](./images/Dash4.png)
## 🎯 Features

- **Real-time ML Predictions** - Random Forest model trained on 50,000+ real data points
- **Interactive Dashboard** - Modern UI with live sliders and instant feedback
- **Dynamic Recommendations** - Context-aware suggestions based on risk factors
- **Risk Analytics** - Visual distribution charts and prediction tracking
- **RESTful API** - Easy integration with other systems
- **Mobile Responsive** - Works seamlessly on all devices

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/Mark-wj/flood-risk-prediction.git
cd flood-risk-prediction

# Install dependencies
pip install -r requirements.txt


# Train the model
python flood_risk.py

# Start the API server
python flask_api.py


```

---

## 📊 Model Details

### Algorithm
- **Type:** Random Forest Classifier
- **Trees:** 50 decision trees
- **Max Depth:** 8 levels
- **Accuracy:** 87.3%
- **F1-Score:** 86.8%

### Input Features (6)
1. **Monsoon Intensity** (1-10) - Rainfall severity
2. **Topography & Drainage** (1-10) - Natural drainage quality
3. **River Management** (1-10) - River control effectiveness
4. **Deforestation** (1-10) - Forest cover loss
5. **Urbanization** (1-10) - Urban development level
6. **Climate Change** (1-10) - Regional climate impact

### Output
- **Risk Level:** Low, Medium, or High
- **Confidence Score:** Model certainty percentage
- **Probability Distribution:** Risk breakdown across all categories
- **Recommendations:** Tailored action items

---

## 📈 Dataset

### Source
Real flood risk data from Kaggle:
- [Flood Prediction Dataset](https://www.kaggle.com/datasets/naiyakhalid/flood-prediction-dataset)
- 50,000+ samples across 120 countries
- 20 environmental and social factors

### Data Processing
1. Feature selection (6 most important)
2. Missing value imputation
3. Feature scaling (StandardScaler)
4. Train/test split (80/20)
5. Stratified sampling for balanced classes

---

## 🎨 Dashboard Features

### Real-time Updates
- Live prediction counter
- Interactive sliders with instant feedback
- Animated probability bars
- Color-coded risk levels

### Visualizations
- Risk distribution doughnut chart
- Probability breakdowns
- Prediction history tracking

### Responsive Design
- Mobile-friendly interface
- Touch-optimized controls
- Adaptive layouts

---

## 🤝 Contributing

Contributions welcome! Please follow these steps:

1. Fork the repository
2. Create feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit changes (`git commit -m 'Add AmazingFeature'`)
4. Push to branch (`git push origin feature/AmazingFeature`)
5. Open Pull Request
---

## 🌟 Acknowledgments

- **Dataset:** Kaggle Flood Prediction Dataset
- **Framework:** Flask, scikit-learn
- **UI Libraries:** Chart.js
- **Inspiration:** UN SDG 13 - Climate Action

---

## 📧 Contact

**Project Maintainer:** Mark Njenga Wanjiku
- Email: marknjenga25@gmail.com
- GitHub: [@Mark-wj](https://github.com/Mark-wj)

---

## 🚨 Disclaimer

This tool is designed for **planning and preparedness purposes only**. It should not be used as the sole basis for emergency response decisions. Always consult local meteorological services and disaster management authorities for real-time flood warnings.

---

## 🔮 Future Enhancements

- [ ] Real-time weather API integration
- [ ] Geolocation-based predictions
- [ ] Historical trend analysis
- [ ] PDF report generation
- [ ] Email alert system
- [ ] Mobile app (React Native)
- [ ] Multi-language support
- [ ] Integration with GIS systems

---

**Made with ❤️ for Climate Action**
