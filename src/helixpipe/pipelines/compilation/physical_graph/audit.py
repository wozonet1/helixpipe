from helixpipe.diagnostics import AuditPipelineContext, AuditStepContext

PHYSICAL_GRAPH_DATA_LAYER = "relation_record"
VALIDATE_ENTITIES_STEP = "validate_entities"


def physical_graph_audit_context() -> AuditPipelineContext:
    return AuditPipelineContext(data_layer=PHYSICAL_GRAPH_DATA_LAYER)


def validate_entities_audit_context() -> AuditStepContext:
    return physical_graph_audit_context().for_step(VALIDATE_ENTITIES_STEP)
