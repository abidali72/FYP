import { ArrowLeft } from "lucide-react";
import { useNavigate } from "react-router-dom";
import { Button, EmptyState } from "../components/ui";

export function NotFoundPage() {
  const navigate = useNavigate();

  return (
    <EmptyState
      title="Page not found"
      description="This page doesn't exist."
      action={
        <Button
          variant="outline"
          size="sm"
          onClick={() => navigate("/workspace")}
          leftIcon={<ArrowLeft className="h-3.5 w-3.5" aria-hidden="true" />}
        >
          Back to workspace
        </Button>
      }
    />
  );
}
