import os
import joblib
import pandas as pd
from datetime import datetime
from src.predict import load_model, predict_fault
from src.train_model import train_model

# === Path Configuration ===
data_path = "data/artificial_dataset_expanded.xlsx"
model_path = "models/trained_model.pkl"
log_file = "outputs/logs.txt"

# === Ensure directories exist ===
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# === Function to assign severity ===
def get_severity(fault, confidence):
    if fault is None or fault.lower() == "normal":
        return "NONE"
    elif confidence >= 90:
        return "CRITICAL"
    elif confidence >= 70:
        return "MAJOR"
    else:
        return "MINOR"

# === Professional Output Formatting ===
def log_diagnostic_report(sample_input, fault, conf, status, act_info, log_to_file=True):
    """Generate and log professional diagnostic report"""
    
    report = []
    report.append("="*60)
    report.append("              POWER LINE DIAGNOSTIC REPORT")
    report.append("="*60)
    report.append(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("-"*60)
    
    # Sensor Readings Section
    report.append("SENSOR READINGS:")
    report.append(f"  Tilt:        {sample_input['tilt']:>8.2f}°")
    report.append(f"  Current:     {sample_input['current']:>8.2f} A")
    report.append(f"  Voltage:     {sample_input['voltage']:>8.2f} V")
    report.append(f"  Vibration:   {sample_input['vibration']:>8.2f} g")
    report.append(f"  Frequency:   {sample_input['frequency']:>8.2f} Hz")
    report.append(f"  Weather:     {sample_input['weather']:>8}")
    report.append("-"*60)
    
    # Diagnostic Results Section
    report.append("DIAGNOSTIC RESULTS:")
    report.append(f"  Status:      {status}")
    
    if fault:
        report.append(f"  Fault Type:  {fault.replace('_', ' ').title()}")
        report.append(f"  Confidence:  {conf:>8.2f}%")
        severity = get_severity(fault, conf)
        report.append(f"  Severity:    {severity:>8}")
    else:
        report.append(f"  Confidence:  {'N/A':>8}")
        report.append(f"  Severity:    {'NONE':>8}")
    
    report.append("-"*60)
    
    # Recommended Actions Section
    report.append("RECOMMENDED ACTIONS:")
    report.append(f"  Action:      {act_info['action']}")
    report.append(f"  Priority:    {act_info['priority']:>8}")
    report.append(f"  Details:     {act_info['details']}")
    report.append("="*60)
    report.append("")  # Empty line for separation
    
    # Convert to string
    report_text = "\n".join(report)
    
    # Print to console
    print(report_text)
    
    # Save to log file if requested
    if log_to_file:
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(report_text + "\n")
            print(f"📝 Report saved to {log_file}")
        except Exception as e:
            print(f"❌ Error saving to log file: {str(e)}")
    
    return report_text

# === Initialize log file with header ===
def initialize_log():
    """Create log file with header if it doesn't exist"""
    if not os.path.exists(log_file):
        try:
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("POWER LINE DIAGNOSTIC SYSTEM - LOG FILE\n")
                f.write(f"Created: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write("="*60 + "\n\n")
            print(f"📁 Created new log file: {log_file}")
        except Exception as e:
            print(f"❌ Error creating log file: {str(e)}")

# === Main Program ===
def main():
    # === Train Model Only If Not Already Trained ===
    if not os.path.exists(model_path):
        print("🔄 Training diagnostic model...")
        train_model(data_path, model_path)
    else:
        print("✅ Model loaded successfully")

    # === Load Model ===
    model = load_model(model_path)
    
    # === Initialize logging ===
    initialize_log()

    while True:
        print("\n" + "="*60)
        print("POWER LINE MONITORING SYSTEM - ENTER SENSOR VALUES")
        print("="*60)
        print("Type 'exit' to quit or enter values to diagnose")
        print("-"*60)

        try:
            tilt = input("Tilt (degrees): ")
            if tilt.lower() == 'exit':
                break
            
            tilt = float(tilt)
            current = float(input("Current (A): "))
            voltage = float(input("Voltage (V): "))
            vibration = float(input("Vibration (g): "))
            frequency = float(input("Frequency (Hz): "))
            weather = input("Weather (Sunny/Windy/Rainy/Cloudy/Storm/Foggy): ")

            sample_input = {
                "tilt": tilt,
                "current": current,
                "voltage": voltage,
                "vibration": vibration,
                "frequency": frequency,
                "weather": weather
            }

            # === Predict Fault ===
            fault, conf, status, act_info = predict_fault(model, sample_input)
            
            # === Log Professional Report ===
            log_diagnostic_report(sample_input, fault, conf, status, act_info, log_to_file=True)
            
        except ValueError:
            print("❌ Invalid input. Please enter numeric values where required.")
            # Log the error too
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"[ERROR] Invalid input at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            print(error_msg)
            # Log the error
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"[ERROR] {error_msg} at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    print("\n🔚 System shutdown. Thank you for using Power Line Diagnostic System.")

    # Add shutdown message to log
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(f"\nSystem shutdown at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")

if __name__ == "__main__":
    main()