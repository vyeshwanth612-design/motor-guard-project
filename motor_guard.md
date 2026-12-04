#include <Wire.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <math.h>

// ======================================
// MOTORGUARD v4 (v3 + FFT)
// No extra library is needed for the FFT.
// ======================================

#define SDA_PIN 21
#define SCL_PIN 22
#define TEMP_PIN 4

#define RED_LED 25
#define GREEN_LED 26
#define BUZZER 27

#define MPU_ADDR 0x68

// Active buzzer: HIGH = sound, LOW = silent.
#define BUZZER_ON HIGH
#define BUZZER_OFF LOW

// ======================================
// SAMPLING
// SAMPLE_COUNT must be a power of 2 for the FFT.
// 256 samples at 1 kHz: bins are 3.9 Hz apart,
// frequencies up to 500 Hz (the MPU6050 low-pass
// filter is set to 184 Hz).
// ======================================

#define SAMPLE_COUNT 256
#define SAMPLE_INTERVAL_US 1000
#define SAMPLE_RATE_HZ 1000.0f
#define LSB_PER_G 16384.0f

// ======================================
// VIBRATION THRESHOLDS
// ======================================

#define CAL_WINDOWS 8
#define RMS_STD_FACTOR 4.0
#define RMS_MIN_MARGIN 0.015
#define RMS_MIN_RATIO 1.5
#define ACCEL_CHANGE_LIMIT 0.10

#define CONFIRM_WINDOWS 3
#define CLEAR_WINDOWS 3
#define SENSOR_FAIL_LIMIT 3

// ======================================
// FFT SETTINGS
// FFT_MIN_BIN 2 ignores everything below about 8 Hz.
// USE_FFT_ALARM 1 = the FFT peak can also raise the
// alarm. Set to 0 to use the FFT for display only.
// ======================================

#define FFT_MIN_BIN 2
#define USE_FFT_ALARM 1
#define PEAK_STD_FACTOR 4.0
#define PEAK_MIN_MARGIN 0.01
#define PEAK_MIN_RATIO 1.5

// ======================================
// RMS TREND PREDICTION (linear regression)
// Uses recent RMS windows to estimate the
// RMS level a few windows ahead. This is a
// trend forecast, not a trained failure model.
// ======================================
#define PREDICTION_HISTORY 12
#define PREDICTION_HORIZON 5
#define PREDICTION_MARGIN 1.10f

// ======================================
// TEMPERATURE
// ======================================

#define TEMP_LIMIT 50.0
#define TEMP_HYSTERESIS 2.0
#define TEMP_CONVERSION_MS 800

#define FILTER_MEDIAN 1
#define FILTER_EMA 2
#define TEMP_FILTER FILTER_MEDIAN

#define MEDIAN_SIZE 5
#define EMA_ALPHA 0.3

OneWire oneWire(TEMP_PIN);
DallasTemperature tempSensor(&oneWire);

// ======================================
// GLOBALS
// ======================================

int16_t rawX[SAMPLE_COUNT];
int16_t rawY[SAMPLE_COUNT];
int16_t rawZ[SAMPLE_COUNT];

float fftRe[SAMPLE_COUNT];
float fftIm[SAMPLE_COUNT];
float spectrum[SAMPLE_COUNT / 2];
float hann[SAMPLE_COUNT];

bool mpuReady = false;
bool tempReady = false;

float baselineRMS = 0.0;
float baselineStd = 0.0;
float baselineX = 0.0;
float baselineY = 0.0;
float baselineZ = 0.0;
float vibrationLimit = 0.08;

float baselinePeakHz = 0.0;
float baselinePeakAmp = 0.0;
float peakLimit = 0.05;
float peakHz = 0.0;
float peakAmp = 0.0;
bool dumpSpectrum = false;

float rmsHistory[PREDICTION_HISTORY] = {0};
int rmsHistoryCount = 0;
float predictedRMS = 0.0f;
float rmsTrendSlope = 0.0f;
bool predictiveWarning = false;

int warnCount = 0;
int clearCount = 0;
int mpuFailCount = 0;
bool vibrationAlarm = false;

float medianBuf[MEDIAN_SIZE];
int medianIdx = 0;
float emaValue = 0;
bool filterReady = false;

float temperature = NAN;
bool tempAlarm = false;
bool tempFault = false;
bool tempRequested = false;
unsigned long lastTempRequest = 0;
unsigned long lastTempRetry = 0;

// ======================================
// MPU6050
// ======================================

bool writeReg(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool initializeMPU() {

  if (!writeReg(0x6B, 0x00)) {
    return false;
  }

  delay(100);

  writeReg(0x6B, 0x01);          // stable PLL clock
  writeReg(0x1A, 0x01);          // low-pass filter 184 Hz
  writeReg(0x1C, 0x00);          // +/-2g range
  writeReg(0x19, 0x00);          // 1 kHz output rate

  return true;
}

bool readRaw(int16_t &ax, int16_t &ay, int16_t &az) {

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);

  if (Wire.endTransmission(false) != 0) {
    return false;
  }

  if (Wire.requestFrom(MPU_ADDR, 6) != 6) {
    return false;
  }

  uint8_t b[6];

  for (int i = 0; i < 6; i++) {
    b[i] = Wire.read();
  }

  ax = (int16_t)((b[0] << 8) | b[1]);
  ay = (int16_t)((b[2] << 8) | b[3]);
  az = (int16_t)((b[4] << 8) | b[5]);

  return true;
}

bool measureVibration(
  float &rms,
  float &meanX,
  float &meanY,
  float &meanZ
) {

  int32_t sumX = 0;
  int32_t sumY = 0;
  int32_t sumZ = 0;

  uint32_t nextTime = micros();

  for (int i = 0; i < SAMPLE_COUNT; i++) {

    while ((int32_t)(micros() - nextTime) < 0) {
      // wait for the next sample time
    }

    nextTime += SAMPLE_INTERVAL_US;

    if (!readRaw(rawX[i], rawY[i], rawZ[i])) {
      return false;
    }

    sumX += rawX[i];
    sumY += rawY[i];
    sumZ += rawZ[i];
  }

  float avgX = (float)sumX / SAMPLE_COUNT;
  float avgY = (float)sumY / SAMPLE_COUNT;
  float avgZ = (float)sumZ / SAMPLE_COUNT;

  double sumSquares = 0;

  for (int i = 0; i < SAMPLE_COUNT; i++) {

    double dx = rawX[i] - avgX;
    double dy = rawY[i] - avgY;
    double dz = rawZ[i] - avgZ;

    sumSquares += dx * dx + dy * dy + dz * dz;
  }

  rms = sqrt(sumSquares / SAMPLE_COUNT) / LSB_PER_G;

  meanX = avgX / LSB_PER_G;
  meanY = avgY / LSB_PER_G;
  meanZ = avgZ / LSB_PER_G;

  return true;
}

// ======================================
// FFT (radix-2, in place)
// ======================================

void fftInPlace(float *re, float *im, int n) {

  // Bit-reversal reordering
  for (int i = 1, j = 0; i < n; i++) {

    int bit = n >> 1;

    for (; j & bit; bit >>= 1) {
      j ^= bit;
    }

    j ^= bit;

    if (i < j) {
      float tr = re[i];
      re[i] = re[j];
      re[j] = tr;

      float ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  // Butterflies
  for (int len = 2; len <= n; len <<= 1) {

    float angle = -2.0f * PI / len;
    float wlr = cosf(angle);
    float wli = sinf(angle);

    for (int i = 0; i < n; i += len) {

      float wr = 1.0f;
      float wi = 0.0f;

      for (int k = 0; k < len / 2; k++) {

        int a = i + k;
        int b = i + k + len / 2;

        float ur = re[a];
        float ui = im[a];

        float vr = re[b] * wr - im[b] * wi;
        float vi = re[b] * wi + im[b] * wr;

        re[a] = ur + vr;
        im[a] = ui + vi;
        re[b] = ur - vr;
        im[b] = ui - vi;

        float nwr = wr * wlr - wi * wli;
        wi = wr * wli + wi * wlr;
        wr = nwr;
      }
    }
  }
}

// Uses the samples from the last measureVibration().
// Adds the power of the X, Y and Z axes, then finds the
// strongest frequency (peakHz) and its size in g (peakAmp).
void computeSpectrum() {

  for (int k = 0; k < SAMPLE_COUNT / 2; k++) {
    spectrum[k] = 0;
  }

  const int16_t *axes[3] = { rawX, rawY, rawZ };

  for (int a = 0; a < 3; a++) {

    const int16_t *src = axes[a];

    float mean = 0;

    for (int i = 0; i < SAMPLE_COUNT; i++) {
      mean += src[i];
    }

    mean /= SAMPLE_COUNT;

    for (int i = 0; i < SAMPLE_COUNT; i++) {
      fftRe[i] = (src[i] - mean) * hann[i];
      fftIm[i] = 0;
    }

    fftInPlace(fftRe, fftIm, SAMPLE_COUNT);

    for (int k = 0; k < SAMPLE_COUNT / 2; k++) {
      spectrum[k] += fftRe[k] * fftRe[k] + fftIm[k] * fftIm[k];
    }
  }

  int peakBin = FFT_MIN_BIN;

  for (int k = FFT_MIN_BIN; k < SAMPLE_COUNT / 2; k++) {
    if (spectrum[k] > spectrum[peakBin]) {
      peakBin = k;
    }
  }

  // Refine the peak position between bins
  float pos = peakBin;

  if (peakBin > FFT_MIN_BIN && peakBin < SAMPLE_COUNT / 2 - 1) {

    float m1 = sqrtf(spectrum[peakBin - 1]);
    float m2 = sqrtf(spectrum[peakBin]);
    float m3 = sqrtf(spectrum[peakBin + 1]);

    float denom = m1 - 2.0f * m2 + m3;

    if (fabsf(denom) > 1e-6f) {
      pos += 0.5f * (m1 - m3) / denom;
    }
  }

  peakHz = pos * (SAMPLE_RATE_HZ / SAMPLE_COUNT);

  // Hann window: amplitude = 4 x |X| / N
  peakAmp = sqrtf(spectrum[peakBin]) * 4.0f / SAMPLE_COUNT / LSB_PER_G;
}

void printSpectrum() {

  Serial.println("--- SPECTRUM (Hz, amplitude g) ---");

  for (int k = FFT_MIN_BIN; k < SAMPLE_COUNT / 2; k++) {

    float hz = k * (SAMPLE_RATE_HZ / SAMPLE_COUNT);
    float amp = sqrtf(spectrum[k]) * 4.0f / SAMPLE_COUNT / LSB_PER_G;

    Serial.print(hz, 1);
    Serial.print(",");
    Serial.println(amp, 5);
  }

  Serial.println("--- END SPECTRUM ---");
}

// ======================================
// LIGHTWEIGHT PREDICTION MODEL
// Least-squares linear regression over the
// latest 12 RMS windows. No moving-average
// filter is used; this predicts a future trend.
// ======================================

void resetPredictionHistory() {
  rmsHistoryCount = 0;
  predictedRMS = 0.0f;
  rmsTrendSlope = 0.0f;
  predictiveWarning = false;
  for (int i = 0; i < PREDICTION_HISTORY; i++) {
    rmsHistory[i] = 0.0f;
  }
}

void updateRMSPrediction(float currentRMS) {
  // Keep the newest measurements in chronological order.
  if (rmsHistoryCount < PREDICTION_HISTORY) {
    rmsHistory[rmsHistoryCount++] = currentRMS;
  } else {
    for (int i = 0; i < PREDICTION_HISTORY - 1; i++) {
      rmsHistory[i] = rmsHistory[i + 1];
    }
    rmsHistory[PREDICTION_HISTORY - 1] = currentRMS;
  }

  predictedRMS = currentRMS;
  rmsTrendSlope = 0.0f;
  predictiveWarning = false;

  // Wait for a complete history before forecasting.
  if (rmsHistoryCount < PREDICTION_HISTORY) {
    return;
  }

  const float meanX = (PREDICTION_HISTORY - 1) * 0.5f;
  float meanY = 0.0f;
  for (int i = 0; i < PREDICTION_HISTORY; i++) {
    meanY += rmsHistory[i];
  }
  meanY /= PREDICTION_HISTORY;

  float numerator = 0.0f;
  float denominator = 0.0f;
  for (int i = 0; i < PREDICTION_HISTORY; i++) {
    float dx = (float)i - meanX;
    numerator += dx * (rmsHistory[i] - meanY);
    denominator += dx * dx;
  }

  if (denominator > 0.0f) {
    rmsTrendSlope = numerator / denominator;
  }

  // Forecast five measurement windows beyond the newest point.
  predictedRMS = meanY + rmsTrendSlope *
    ((PREDICTION_HISTORY - 1 + PREDICTION_HORIZON) - meanX);

  if (predictedRMS < 0.0f) {
    predictedRMS = 0.0f;
  }

  // Only issue an early warning when the current value is
  // still below its limit but a rising trend is forecast to cross it.
  predictiveWarning =
    (currentRMS < vibrationLimit) &&
    (rmsTrendSlope > 0.0f) &&
    (predictedRMS >= vibrationLimit * PREDICTION_MARGIN);
}

// ======================================
// CALIBRATION
// Run the motor normally BEFORE this runs.
// Send 'c' in the Serial Monitor to recalibrate.
// ======================================

void calibrateSensor() {

  Serial.println();
  Serial.println("CALIBRATION STARTED");
  Serial.println("Motor must be running NORMALLY and sensor mounted.");
  Serial.println("Starting in 3 seconds...");

  delay(3000);

  float sumRMS = 0;
  float sumRMS2 = 0;
  float sumX = 0;
  float sumY = 0;
  float sumZ = 0;
  float sumPeak = 0;
  float sumPeak2 = 0;
  float sumHz = 0;

  for (int i = 0; i < CAL_WINDOWS; i++) {

    float rms, x, y, z;

    if (!measureVibration(rms, x, y, z)) {
      Serial.println("CALIBRATION FAILED (MPU6050 read error)");
      mpuReady = false;
      return;
    }

    computeSpectrum();

    sumRMS += rms;
    sumRMS2 += rms * rms;
    sumX += x;
    sumY += y;
    sumZ += z;
    sumPeak += peakAmp;
    sumPeak2 += peakAmp * peakAmp;
    sumHz += peakHz;

    Serial.print("Calibration window ");
    Serial.print(i + 1);
    Serial.print("/");
    Serial.println(CAL_WINDOWS);
  }

  baselineRMS = sumRMS / CAL_WINDOWS;

  float variance =
    (sumRMS2 / CAL_WINDOWS) - (baselineRMS * baselineRMS);

  if (variance < 0) {
    variance = 0;
  }

  baselineStd = sqrt(variance);

  baselineX = sumX / CAL_WINDOWS;
  baselineY = sumY / CAL_WINDOWS;
  baselineZ = sumZ / CAL_WINDOWS;

  float byStd =
    baselineRMS + fmax(RMS_STD_FACTOR * baselineStd, RMS_MIN_MARGIN);

  float byRatio = baselineRMS * RMS_MIN_RATIO;

  vibrationLimit = fmax(byStd, byRatio);

  // FFT baseline
  baselinePeakAmp = sumPeak / CAL_WINDOWS;
  baselinePeakHz = sumHz / CAL_WINDOWS;

  float peakVar =
    (sumPeak2 / CAL_WINDOWS) - (baselinePeakAmp * baselinePeakAmp);

  if (peakVar < 0) {
    peakVar = 0;
  }

  float peakStd = sqrt(peakVar);

  float peakByStd =
    baselinePeakAmp + fmax(PEAK_STD_FACTOR * peakStd, PEAK_MIN_MARGIN);

  float peakByRatio = baselinePeakAmp * PEAK_MIN_RATIO;

  peakLimit = fmax(peakByStd, peakByRatio);

  Serial.println();
  Serial.println("CALIBRATION COMPLETE");

  Serial.print("Baseline RMS: ");
  Serial.print(baselineRMS, 4);
  Serial.println(" g");

  Serial.print("Baseline variation: ");
  Serial.print(baselineStd, 4);
  Serial.println(" g");

  Serial.print("RMS alarm limit: ");
  Serial.print(vibrationLimit, 4);
  Serial.println(" g");

  Serial.print("Baseline FFT peak: ");
  Serial.print(baselinePeakHz, 1);
  Serial.print(" Hz at ");
  Serial.print(baselinePeakAmp, 4);
  Serial.println(" g");

  Serial.print("FFT peak alarm limit: ");
  Serial.print(peakLimit, 4);
  Serial.println(" g");

  if (baselineStd > baselineRMS * 0.3) {
    Serial.println("WARNING: baseline is unsteady. Check the mount and recalibrate (send 'c').");
  }

  warnCount = 0;
  clearCount = 0;
  vibrationAlarm = false;
  resetPredictionHistory();
}

// ======================================
// TEMPERATURE FILTER
// ======================================

float filterTemperature(float raw) {

#if TEMP_FILTER == FILTER_MEDIAN

  if (!filterReady) {
    for (int i = 0; i < MEDIAN_SIZE; i++) {
      medianBuf[i] = raw;
    }
    medianIdx = 0;
    filterReady = true;
  }

  medianBuf[medianIdx] = raw;
  medianIdx = (medianIdx + 1) % MEDIAN_SIZE;

  float s[MEDIAN_SIZE];

  for (int i = 0; i < MEDIAN_SIZE; i++) {
    s[i] = medianBuf[i];
  }

  for (int i = 1; i < MEDIAN_SIZE; i++) {

    float v = s[i];
    int j = i - 1;

    while (j >= 0 && s[j] > v) {
      s[j + 1] = s[j];
      j--;
    }

    s[j + 1] = v;
  }

  return s[MEDIAN_SIZE / 2];

#else

  if (!filterReady) {
    emaValue = raw;
    filterReady = true;
  } else {
    emaValue = EMA_ALPHA * raw + (1.0 - EMA_ALPHA) * emaValue;
  }

  return emaValue;

#endif
}

// ======================================
// DS18B20 (non-blocking, filtered)
// ======================================

void configureTemperature() {
  tempSensor.setResolution(12);
  tempSensor.setWaitForConversion(false);
}

void updateTemperature() {

  unsigned long now = millis();

  if (!tempReady) {

    tempFault = true;

    if (now - lastTempRetry >= 5000) {

      lastTempRetry = now;

      tempSensor.begin();

      if (tempSensor.getDeviceCount() > 0) {
        tempReady = true;
        configureTemperature();
        tempRequested = false;
      }
    }

    return;
  }

  if (!tempRequested) {
    tempSensor.requestTemperatures();
    lastTempRequest = now;
    tempRequested = true;
    return;
  }

  if (now - lastTempRequest < TEMP_CONVERSION_MS) {
    return;
  }

  float t = tempSensor.getTempCByIndex(0);
  tempRequested = false;

  if (t == DEVICE_DISCONNECTED_C) {
    tempFault = true;
    filterReady = false;
    return;
  }

  // 85.0 C is the sensor's power-on default, not a real reading
  if (t == 85.0) {
    return;
  }

  tempFault = false;

  temperature = filterTemperature(t);

  if (temperature >= TEMP_LIMIT) {
    tempAlarm = true;
  } else if (temperature < TEMP_LIMIT - TEMP_HYSTERESIS) {
    tempAlarm = false;
  }
}

// ======================================
// SERIAL COMMANDS
//   c = recalibrate
//   s = print the full spectrum once
// ======================================

void handleSerial() {

  while (Serial.available()) {

    char c = Serial.read();

    if ((c == 'c' || c == 'C') && mpuReady) {
      calibrateSensor();
    }

    if (c == 's' || c == 'S') {
      dumpSpectrum = true;
    }
  }
}

// ======================================
// SETUP
// ======================================

void setup() {

  Serial.begin(115200);

  pinMode(RED_LED, OUTPUT);
  pinMode(GREEN_LED, OUTPUT);
  pinMode(BUZZER, OUTPUT);

  digitalWrite(RED_LED, LOW);
  digitalWrite(GREEN_LED, LOW);
  digitalWrite(BUZZER, BUZZER_OFF);

  // Hann window for the FFT
  for (int i = 0; i < SAMPLE_COUNT; i++) {
    hann[i] = 0.5f * (1.0f - cosf(2.0f * PI * i / (SAMPLE_COUNT - 1)));
  }

  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(400000);

  Serial.println("================================");
  Serial.println("     MOTORGUARD SYSTEM v5");
  Serial.println("================================");

  mpuReady = initializeMPU();

  Serial.println(mpuReady ? "MPU6050: CONNECTED" : "MPU6050: ERROR");

  tempSensor.begin();

  tempReady = tempSensor.getDeviceCount() > 0;

  if (tempReady) {
    configureTemperature();
  }

  tempFault = !tempReady;

  Serial.print("DS18B20 sensors found: ");
  Serial.println(tempSensor.getDeviceCount());

#if TEMP_FILTER == FILTER_MEDIAN
  Serial.println("Temperature filter: median (5)");
#else
  Serial.println("Temperature filter: EMA");
#endif

  Serial.println("FFT: 256 points, nominal 1 kHz sampling, Hann window");
  Serial.println("Prediction: linear regression on 12 RMS windows, 5-window forecast");

  if (mpuReady) {
    calibrateSensor();
  }

  Serial.println();
  Serial.println("MONITORING STARTED ('c' = recalibrate, 's' = spectrum)");
  Serial.println("--------------------------------");
}

// ======================================
// MAIN LOOP
// ======================================

void loop() {

  handleSerial();
  updateTemperature();

  float rms = 0;
  float meanX = 0;
  float meanY = 0;
  float meanZ = 0;
  float meanShift = 0;

  bool vibrationWarning = false;

  // ------------------------------------
  // VIBRATION + FFT
  // ------------------------------------

  if (mpuReady) {

    if (measureVibration(rms, meanX, meanY, meanZ)) {

      mpuFailCount = 0;

      computeSpectrum();
      updateRMSPrediction(rms);

      meanShift = sqrt(
        pow(meanX - baselineX, 2) +
        pow(meanY - baselineY, 2) +
        pow(meanZ - baselineZ, 2)
      );

      if (rms > vibrationLimit ||
          meanShift > ACCEL_CHANGE_LIMIT) {

        vibrationWarning = true;
      }

#if USE_FFT_ALARM
      if (peakAmp > peakLimit) {
        vibrationWarning = true;
      }
#endif

      if (predictiveWarning) {
        vibrationWarning = true;
      }

      if (dumpSpectrum) {
        printSpectrum();
        dumpSpectrum = false;
      }

    } else {

      mpuFailCount++;
      resetPredictionHistory();
    }
  }

  if (vibrationWarning) {
    warnCount++;
    clearCount = 0;
  } else {
    clearCount++;
    warnCount = 0;
  }

  if (warnCount >= CONFIRM_WINDOWS) {
    vibrationAlarm = true;
  }

  if (clearCount >= CLEAR_WINDOWS) {
    vibrationAlarm = false;
  }

  // ------------------------------------
  // STATUS
  // ------------------------------------

  bool sensorError =
    !mpuReady ||
    mpuFailCount >= SENSOR_FAIL_LIMIT ||
    tempFault;

  const char *status;

  if (sensorError) {
    status = "SENSOR ERROR";
  } else if (vibrationAlarm && tempAlarm) {
    status = "VIBRATION + TEMPERATURE WARNING";
  } else if (tempAlarm) {
    status = "HIGH TEMPERATURE";
  } else if (predictiveWarning && vibrationAlarm && rms < vibrationLimit) {
    status = "PREDICTED VIBRATION RISK";
  } else if (vibrationAlarm) {
    status = "ABNORMAL VIBRATION";
  } else {
    status = "NORMAL";
  }

  bool alarm = sensorError || vibrationAlarm || tempAlarm;

  if (alarm) {
    digitalWrite(GREEN_LED, LOW);
    digitalWrite(RED_LED, HIGH);
    digitalWrite(BUZZER, BUZZER_ON);
  } else {
    digitalWrite(RED_LED, LOW);
    digitalWrite(GREEN_LED, HIGH);
    digitalWrite(BUZZER, BUZZER_OFF);
  }

  // ------------------------------------
  // SERIAL OUTPUT (one line per window)
  // ------------------------------------

  Serial.print("RMS ");
  Serial.print(rms, 4);
  Serial.print(" g | Limit ");
  Serial.print(vibrationLimit, 4);
  Serial.print(" g | Peak ");
  Serial.print(peakHz, 1);
  Serial.print(" Hz ");
  Serial.print(peakAmp, 4);
  Serial.print(" g | Predicted RMS(+5 windows) ");
  if (rmsHistoryCount < PREDICTION_HISTORY) {
    Serial.print("WARMING UP");
  } else {
    Serial.print(predictedRMS, 4);
    Serial.print(" g (");
    Serial.print(rmsTrendSlope >= 0.0f ? "RISING" : "FALLING");
    Serial.print(")");
  }
  Serial.print(" | Shift ");
  Serial.print(meanShift, 3);
  Serial.print(" g | Temp ");

  if (isnan(temperature)) {
    Serial.print("--");
  } else {
    Serial.print(temperature, 1);
  }

  Serial.print(" C | ");
  Serial.println(status);
}
