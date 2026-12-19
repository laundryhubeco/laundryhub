
# Pure Python inference untuk ketiga model LaundryHub.
# Tidak membutuhkan scikit-learn, scipy, atau joblib.

COMPLETION_SERVICES = [
    "Bed Cover",
    "Cuci Lipat Kiloan",
    "Cuci Sepatu",
    "Cuci Setrika Kiloan",
    "Express Cuci Setrika (24 Jam)",
    "Gordyn",
    "Jaket",
    "Selimut",
    "Setrika Saja",
    "Sprei, Bantal & Guling",
]

COMPLETION_COEFFICIENTS = [
    -0.8717928397115916,
    -0.12064639571395475,
    24.376775613282387,
    -0.0020435429427412277,
    -24.183783272475313,
    25.09671270306743,
    -0.7536016749950415,
    0.32590294664656616,
    -23.62879943517216,
    -0.2387241019856079,
    0.008385550072159909,
    -0.3153899213424204,
    -0.9672796297898749,
]

COMPLETION_INTERCEPT = 62.60811054190648

FORECAST_FEATURES = [
    "day_of_week",
    "is_weekend",
    "is_month_start",
    "month",
    "is_holiday_closed",
    "is_pre_lebaran",
    "trend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "lag_14",
    "rolling_mean_14",
    "rolling_std_7",
    "rolling_max_7",
]

RIDGE_MEAN = [
    2.991279069767442,
    0.28488372093023256,
    0.15988372093023256,
    6.212209302325581,
    0.005813953488372093,
    0.040697674418604654,
    185.5,
    13.05232558139535,
    12.848837209302326,
    12.934385382059798,
    12.636627906976743,
    12.837209302325581,
    4.453748979761926,
    19.688953488372093,
]

RIDGE_SCALE = [
    2.0036114466374984,
    0.4513590438654996,
    0.36649818104833215,
    3.2997131309994527,
    0.07602730715477916,
    0.19758890079030733,
    99.30382671377775,
    5.4886399964176755,
    5.493161587766479,
    3.384803610445675,
    5.459038400386612,
    3.1687556296570105,
    1.374633901858965,
    5.076083348471276,
]

BASELINE_COEFFICIENTS = [
    -0.29258061456471396,
    1.1758385984914466,
    0.4491770254209474,
    -0.1626079427442658,
    -0.8666608717833441,
    0.8188539560767251,
    3.0079575271009196,
    -0.18448847067714652,
    -0.0884983947679738,
    -0.18281972192853485,
    0.6203504706125761,
    0.08526402948600696,
    -0.15962825800651329,
    -0.00809844486375806,
]

BASELINE_INTERCEPT = 13.069767441860465

WEIGHTED_COEFFICIENTS = [
    -0.34275611311355486,
    1.477517831970342,
    0.37733671583155143,
    -0.09049965302574062,
    -0.8976186491246746,
    0.8579009766192102,
    3.5055605659136027,
    -0.12543985316267273,
    -0.17476820319764158,
    -0.0889249330140973,
    0.7160234921949209,
    0.13802743259135325,
    -0.17416479674368143,
    -0.4028425801901156,
]

WEIGHTED_INTERCEPT = 13.701074069876048


def predict_completion(service_name, day_of_week, is_weekend, hour):
    """Prediksi satu layanan menggunakan Linear Regression."""
    values = [
        float(service_name == service)
        for service in COMPLETION_SERVICES
    ]
    values.extend([
        float(day_of_week),
        float(is_weekend),
        float(hour),
    ])

    return COMPLETION_INTERCEPT + sum(
        value * coefficient
        for value, coefficient in zip(
            values, COMPLETION_COEFFICIENTS
        )
    )


def predict_ridge(features, weighted=False):
    """Prediksi jumlah pesanan menggunakan Ridge."""
    coefficients = (
        WEIGHTED_COEFFICIENTS
        if weighted
        else BASELINE_COEFFICIENTS
    )
    intercept = (
        WEIGHTED_INTERCEPT
        if weighted
        else BASELINE_INTERCEPT
    )

    if len(features) != len(FORECAST_FEATURES):
        raise ValueError("Jumlah fitur prediksi Ridge tidak sesuai.")

    result = intercept

    for value, mean, scale, coefficient in zip(
        features, RIDGE_MEAN, RIDGE_SCALE, coefficients
    ):
        result += (
            (float(value) - mean) / scale
        ) * coefficient

    return result
