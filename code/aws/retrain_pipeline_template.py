"""TEMPLATE: SageMaker Pipelines definition for training + Stage B + Stage C.

Written against the SageMaker Python SDK v2 import paths. In SDK v3 several workflow
classes moved (e.g. QualityCheckStep lives under sagemaker.mlops.workflow). Check your
installed version and the AWS page "Baseline calculation, drift detection and lifecycle
with ClarifyCheck and QualityCheck steps" before deploying.

Key Stage C rule: the QualityCheck baseline dataset is ALWAYS canonical training features,
and register_new_baseline is a pipeline parameter that Step Functions sets to true ONLY for
a Stage A decision of "raw" (otherwise the previous baseline is kept).
"""
from sagemaker.drift_check_baselines import DriftCheckBaselines
from sagemaker.model_metrics import MetricsSource, ModelMetrics
from sagemaker.model_monitor.dataset_format import DatasetFormat
from sagemaker.processing import ProcessingInput, ProcessingOutput, ScriptProcessor
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.workflow.check_job_config import CheckJobConfig
from sagemaker.workflow.condition_step import ConditionStep
from sagemaker.workflow.conditions import ConditionEquals
from sagemaker.workflow.fail_step import FailStep
from sagemaker.workflow.functions import JsonGet
from sagemaker.workflow.parameters import ParameterBoolean, ParameterString
from sagemaker.workflow.pipeline import Pipeline
from sagemaker.workflow.properties import PropertyFile
from sagemaker.workflow.quality_check_step import DataQualityCheckConfig, QualityCheckStep
from sagemaker.workflow.step_collections import RegisterModel
from sagemaker.workflow.steps import ProcessingStep, TrainingStep
from sagemaker.inputs import TrainingInput


def build(role, session, bucket, model_package_group, compare_image_uri, pipeline_name="clean-retrain",
          source_dir="aws/retrain", stage_b_code="aws/stage_b_eval.py", defaults=None):
    d = defaults or {}
    decision = ParameterString("StageADecision", default_value="raw")   # "raw" or "mixed"
    event_key = ParameterString("EventKey", default_value="manual")
    register_new_baseline = ParameterBoolean("RegisterNewBaseline", default_value=False)
    train_uri = ParameterString("TrainFeaturesUri", default_value=d.get("TrainFeaturesUri"))  # P if raw, C if mixed
    canon_train_uri = ParameterString("CanonicalTrainFeaturesUri", default_value=d.get("CanonicalTrainFeaturesUri"))
    val_c = ParameterString("ValCanonicalUri", default_value=d.get("ValCanonicalUri"))
    val_p = ParameterString("ValProductionUri", default_value=d.get("ValProductionUri"))
    incumbent_uri = ParameterString("IncumbentModelUri", default_value=d.get("IncumbentModelUri"))

    est = SKLearn(entry_point="train.py", source_dir=source_dir, framework_version="1.2-1", py_version="py3",
                  instance_type="ml.m5.large", instance_count=1, role=role, sagemaker_session=session,
                  output_path=f"s3://{bucket}/models/")
    train = TrainingStep("Train", estimator=est, inputs={"train": TrainingInput(train_uri)})

    evaluation = PropertyFile(name="Evaluation", output_name="evaluation", path="evaluation.json")
    proc = ScriptProcessor(image_uri=compare_image_uri, command=["python3"], role=role,
                           instance_count=1, instance_type="ml.m5.large", sagemaker_session=session)
    stage_b = ProcessingStep(
        "StageB", processor=proc, code=stage_b_code,
        inputs=[ProcessingInput(train.properties.ModelArtifacts.S3ModelArtifacts, "/opt/ml/processing/candidate"),
                ProcessingInput(incumbent_uri, "/opt/ml/processing/incumbent"),
                ProcessingInput(val_c, "/opt/ml/processing/val_canonical"),
                ProcessingInput(val_p, "/opt/ml/processing/val_production")],
        outputs=[ProcessingOutput(output_name="evaluation", source="/opt/ml/processing/evaluation")],
        job_arguments=["--stage-a-decision", decision, "--q-min", "-0.60", "--kappa", "0.02", "--gamma", "0.05"],
        property_files=[evaluation])

    stage_c = QualityCheckStep(
        name="StageCBaseline",
        quality_check_config=DataQualityCheckConfig(
            baseline_dataset=canon_train_uri,                  # canonical features ONLY
            dataset_format=DatasetFormat.csv(header=True),
            output_s3_uri=f"s3://{bucket}/baselines/"),
        check_job_config=CheckJobConfig(role=role, instance_count=1, instance_type="ml.m5.large",
                                        sagemaker_session=session),
        skip_check=True,            # drift-triggered run: drift vs old baseline is expected
        register_new_baseline=register_new_baseline,
        model_package_group_name=model_package_group)

    baselines = DriftCheckBaselines(model_data_statistics=MetricsSource(
        s3_uri=stage_c.properties.BaselineUsedForDriftCheckStatistics, content_type="application/json"),
        model_data_constraints=MetricsSource(
        s3_uri=stage_c.properties.BaselineUsedForDriftCheckConstraints, content_type="application/json"))
    register = RegisterModel(
        name="Register", estimator=est, model_data=train.properties.ModelArtifacts.S3ModelArtifacts,
        content_types=["text/csv"], response_types=["text/csv"],
        inference_instances=["ml.m5.large"], transform_instances=["ml.m5.large"],
        model_package_group_name=model_package_group, approval_status="PendingManualApproval",
        drift_check_baselines=baselines,
        customer_metadata_properties={"clean_retrain_event_key": event_key,
                                      "stage_a_decision": decision})

    gate = ConditionStep(
        "StageBGate",
        conditions=[ConditionEquals(JsonGet(step_name=stage_b.name, property_file=evaluation,
                                            json_path="promote_int"), 1)],
        if_steps=[stage_c, register],
        else_steps=[FailStep("Rejected", error_message="Stage B gate rejected the candidate")])

    return Pipeline(name=pipeline_name, parameters=[decision, event_key, register_new_baseline, train_uri,
                    canon_train_uri, val_c, val_p, incumbent_uri],
                    steps=[train, stage_b, gate], sagemaker_session=session)
