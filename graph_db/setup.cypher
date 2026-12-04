// Diabetes knowledge graph (simple version)
//
// Nodes:          Condition, Prevention, Symptom, RiskFactor, ScreeningTest
// Relationships:  (Prevention)-[:PREVENTS]->(Condition)
//                 (Condition)-[:LEADS_TO]->(Condition)
//                 (Condition)-[:HAS_SYMPTOM]->(Symptom)
//                 (RiskFactor)-[:INCREASES_RISK_OF]->(Condition)
//                 (ScreeningTest)-[:SCREENS_FOR {result}]->(Condition)
//

CREATE
  // Conditions
  (prediabetes:Condition {name: 'Prediabetes'}),
  (type2:Condition       {name: 'Type 2 Diabetes'}),
  (gestational:Condition {name: 'Gestational Diabetes'}),
  (heart:Condition       {name: 'Heart Disease'}),

  // Prevention steps
  (weight:Prevention   {name: 'Lose Weight'}),
  (exercise:Prevention {name: 'Exercise'}),
  (diet:Prevention     {name: 'Healthy Diet'}),
  (smoking:Prevention  {name: 'Stop Smoking'}),

  // Symptoms
  (thirst:Symptom  {name: 'Increased Thirst'}),
  (urine:Symptom   {name: 'Frequent Urination'}),
  (fatigue:Symptom {name: 'Fatigue'}),
  (vision:Symptom  {name: 'Blurred Vision'}),

  // Risk factors
  (obesity:RiskFactor    {name: 'Obesity'}),
  (inactivity:RiskFactor {name: 'Physical Inactivity'}),
  (family:RiskFactor     {name: 'Family History'}),
  (smoker:RiskFactor     {name: 'Smoking'}),

  // Screening tests
  (a1c:ScreeningTest     {name: 'A1C Test'}),
  (fasting:ScreeningTest {name: 'Fasting Glucose Test'}),
  (ogtt:ScreeningTest    {name: 'Glucose Tolerance Test'}),

  // What each prevention step prevents
  (weight)-[:PREVENTS]->(prediabetes),
  (weight)-[:PREVENTS]->(type2),
  (exercise)-[:PREVENTS]->(prediabetes),
  (exercise)-[:PREVENTS]->(type2),
  (diet)-[:PREVENTS]->(prediabetes),
  (diet)-[:PREVENTS]->(type2),
  (smoking)-[:PREVENTS]->(type2),
  (smoking)-[:PREVENTS]->(heart),

  // Which condition can lead to another
  (prediabetes)-[:LEADS_TO]->(type2),
  (gestational)-[:LEADS_TO]->(type2),
  (type2)-[:LEADS_TO]->(heart),

  // Symptoms of each condition
  (type2)-[:HAS_SYMPTOM]->(thirst),
  (type2)-[:HAS_SYMPTOM]->(urine),
  (type2)-[:HAS_SYMPTOM]->(fatigue),
  (type2)-[:HAS_SYMPTOM]->(vision),
  (gestational)-[:HAS_SYMPTOM]->(thirst),
  (gestational)-[:HAS_SYMPTOM]->(urine),

  // What increases the risk of each condition
  (obesity)-[:INCREASES_RISK_OF]->(type2),
  (obesity)-[:INCREASES_RISK_OF]->(prediabetes),
  (inactivity)-[:INCREASES_RISK_OF]->(type2),
  (inactivity)-[:INCREASES_RISK_OF]->(prediabetes),
  (family)-[:INCREASES_RISK_OF]->(type2),
  (smoker)-[:INCREASES_RISK_OF]->(type2),
  (smoker)-[:INCREASES_RISK_OF]->(heart),

  // Which test screens for which condition (result = the value that indicates it)
  (a1c)-[:SCREENS_FOR {result: '5.7-6.4%'}]->(prediabetes),
  (a1c)-[:SCREENS_FOR {result: '6.5% or higher'}]->(type2),
  (fasting)-[:SCREENS_FOR {result: '100-125 mg/dL'}]->(prediabetes),
  (fasting)-[:SCREENS_FOR {result: '126 mg/dL or higher'}]->(type2),
  (ogtt)-[:SCREENS_FOR {result: '140-199 mg/dL'}]->(prediabetes),
  (ogtt)-[:SCREENS_FOR {result: '200 mg/dL or higher'}]->(type2)
