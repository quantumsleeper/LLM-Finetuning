class UnslothNotInstalledError(ImportError):
    """Raised when the unsloth package is not installed.
    
    This exception should be raised when attempting to use Unsloth-dependent
    functionality without having Unsloth installed in the environment.
    """
    
    def __init__(self, message="Unsloth is required but not installed. Remember finetune should be run in a GPU instance"):
        self.message = message 
        super().__init__(self.message)